#include "oasis.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

struct gctx {
    oasis_model * m;
    ggml_context * ctx;
    bool capture;
    std::map<std::string, ggml_tensor *> * captured;
    std::vector<ggml_tensor *> * extra_outputs;
};

ggml_tensor * get_weight(gctx & g, const std::string & name) {
    auto it = g.m->w.find(name);
    if (it == g.m->w.end()) {
        throw std::runtime_error("oasis: missing weight " + name);
    }
    return it->second;
}

ggml_tensor * get_const(gctx & g, const char * name) {
    auto it = g.m->c.find(name);
    if (it == g.m->c.end()) {
        throw std::runtime_error(std::string("oasis: missing constant ") + name);
    }
    return it->second;
}

void mark(gctx & g, ggml_tensor * t, const std::string & name) {
    ggml_set_name(t, name.c_str());
    if (g.capture && g.captured != nullptr) {
        ggml_set_output(t);
        (*g.captured)[name] = t;
        if (g.extra_outputs != nullptr) {
            g.extra_outputs->push_back(t);
        }
    }
}

ggml_tensor * mm(gctx & g, ggml_tensor * a, ggml_tensor * b) {
    return ggml_mul_mat(g.ctx, a, b);
}

ggml_tensor * linear(gctx & g, ggml_tensor * x, const std::string & pfx) {
    ggml_tensor * w = get_weight(g, pfx + ".weight");
    ggml_tensor * b = get_weight(g, pfx + ".bias");
    ggml_tensor * y = mm(g, w, x);
    return ggml_add(g.ctx, y, b);
}

// cos/sin tables in the [2, n_embd/2, ...] form used next to the rotation matrix
ggml_tensor * table_4d(gctx & g, const char * name, int64_t ne2, int64_t ne3) {
    ggml_tensor * tab = get_const(g, name);
    return ggml_view_4d(g.ctx, tab, 2, tab->ne[1], ne2, ne3,
            tab->nb[0] * 2, tab->nb[2], tab->nb[3], 0);
}

// cos/sin tables in the [n_embd, ne1, ne2] form used against the qkv chunk
ggml_tensor * table_3d(gctx & g, const char * name, int64_t ne1, int64_t ne2) {
    ggml_tensor * tab = get_const(g, name);
    const int64_t n_embd = 2 * tab->ne[1];
    return ggml_view_3d(g.ctx, tab, n_embd, ne1, ne2, tab->nb[2], tab->nb[3], 0);
}

// apply_rotary_emb with rotate_half pairs: out = x * cos + rot(x) * sin, where rot swaps
// the adjacent pair with a sign flip. The pair axis becomes ne0 of a 2 element view and
// the rotation is one 2x2 matmul over it.
ggml_tensor * rope_apply(gctx & g,
        ggml_tensor * x, ggml_tensor * cos3, ggml_tensor * sin3,
        ggml_tensor * sin4) {
    ggml_tensor * x2 = ggml_view_4d(g.ctx, x, 2, x->ne[0] / 2, x->ne[1], x->ne[2],
            x->nb[0] * 2, x->nb[1], x->nb[2], 0);
    ggml_tensor * rot = mm(g, get_const(g, "oasis.const.rot2"), x2);
    ggml_tensor * a = ggml_mul(g.ctx, x, cos3);
    // the rotation result is declared as [2, n_embd/2, tokens, T]; same memory layout
    ggml_tensor * b = ggml_reshape_3d(g.ctx, ggml_mul(g.ctx, rot, sin4), x->ne[0], x->ne[1], x->ne[2]);
    return ggml_add(g.ctx, a, b);
}

ggml_tensor * attention(gctx & g, ggml_tensor * x, const std::string & pfx, bool temporal, ggml_tensor * mask) {
    const oasis_hparams & hp = g.m->hp;
    const int64_t n_embd = hp.n_embd;
    const int64_t hd     = hp.head_dim;
    const int64_t nh     = hp.n_head;
    const int64_t p      = x->ne[1];
    const int64_t T      = x->ne[2];

    ggml_tensor * qkv = mm(g, get_weight(g, pfx + ".to_qkv.weight"), x);

    ggml_tensor * q = ggml_view_3d(g.ctx, qkv, n_embd, p, T, qkv->nb[1], qkv->nb[2], 0);
    ggml_tensor * k = ggml_view_3d(g.ctx, qkv, n_embd, p, T, qkv->nb[1], qkv->nb[2], (size_t) n_embd * 4);
    ggml_tensor * v = ggml_view_3d(g.ctx, qkv, n_embd, p, T, qkv->nb[1], qkv->nb[2], (size_t) 2 * n_embd * 4);

    ggml_tensor * cos3 = nullptr;
    ggml_tensor * sin3 = nullptr;
    ggml_tensor * cos4 = nullptr;
    ggml_tensor * sin4 = nullptr;
    if (temporal) {
        cos3 = table_3d(g, "oasis.const.cos_temporal", 1, T);
        sin3 = table_3d(g, "oasis.const.sin_temporal", 1, T);
        cos4 = table_4d(g, "oasis.const.cos_temporal", 1, T);
        sin4 = table_4d(g, "oasis.const.sin_temporal", 1, T);
    } else {
        cos3 = table_3d(g, "oasis.const.cos_spatial", p, 1);
        sin3 = table_3d(g, "oasis.const.sin_spatial", p, 1);
        cos4 = table_4d(g, "oasis.const.cos_spatial", p, 1);
        sin4 = table_4d(g, "oasis.const.sin_spatial", p, 1);
    }

    q = rope_apply(g, q, cos3, sin3, sin4);
    k = rope_apply(g, k, cos3, sin3, sin4);

    ggml_tensor * qf = nullptr;
    ggml_tensor * kf = nullptr;
    ggml_tensor * vf = nullptr;
    if (temporal) {
        // one sequence per spatial position, mask is causal over frames
        qf = ggml_view_4d(g.ctx, q, hd, T, nh, p, q->nb[2], hd * 4, q->nb[1], 0);
        kf = ggml_view_4d(g.ctx, k, hd, T, nh, p, k->nb[2], hd * 4, k->nb[1], 0);
        vf = ggml_view_4d(g.ctx, v, hd, T, nh, p, v->nb[2], hd * 4, v->nb[1], 0);
    } else {
        // one sequence per frame, full attention over the patch grid
        qf = ggml_view_4d(g.ctx, q, hd, p, nh, T, q->nb[1], hd * 4, q->nb[2], 0);
        kf = ggml_view_4d(g.ctx, k, hd, p, nh, T, k->nb[1], hd * 4, k->nb[2], 0);
        vf = ggml_view_4d(g.ctx, v, hd, p, nh, T, v->nb[1], hd * 4, v->nb[2], 0);
    }

    const float scale = 1.0f / sqrtf((float) hd);
    ggml_tensor * a = ggml_flash_attn_ext(g.ctx, qf, kf, vf, mask, scale, 0.0f, 0.0f);

    ggml_tensor * out = nullptr;
    if (!temporal) {
        // [hd, nh, p, T] -> [n_embd, p, T] with head major inside n_embd
        out = ggml_reshape_3d(g.ctx, a, n_embd, p, T);
    } else {
        // [hd, nh, T, p] -> [hd, nh, p, T] -> contiguous -> [n_embd, p, T]
        ggml_tensor * ap = ggml_cont(g.ctx, ggml_permute(g.ctx, a, 0, 1, 3, 2));
        out = ggml_reshape_3d(g.ctx, ap, n_embd, p, T);
    }
    return linear(g, out, pfx + ".to_out");
}

// nn.GELU(approximate="tanh"): 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
ggml_tensor * gelu_tanh(gctx & g, ggml_tensor * x) {
    ggml_tensor * x3 = ggml_mul(g.ctx, ggml_mul(g.ctx, x, x), x);
    ggml_tensor * in = ggml_scale(g.ctx, ggml_add(g.ctx, x, ggml_scale(g.ctx, x3, 0.044715f)), 0.7978845608028654f);
    return ggml_scale(g.ctx, ggml_mul(g.ctx, x, ggml_add(g.ctx, ggml_tanh(g.ctx, in),
            get_const(g, "oasis.const.ones"))), 0.5f);
}

ggml_tensor * mlp(gctx & g, ggml_tensor * x, const std::string & pfx) {
    ggml_tensor * h = linear(g, x, pfx + ".fc1");
    h = gelu_tanh(g, h);
    return linear(g, h, pfx + ".fc2");
}

ggml_tensor * modulate(gctx & g, ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) {
    ggml_tensor * ones = get_const(g, "oasis.const.ones");
    return ggml_add(g.ctx, ggml_mul(g.ctx, x, ggml_add(g.ctx, scale, ones)), shift);
}

// [n_embd * n_chunk, T] -> one [n_embd, 1, T] chunk
ggml_tensor * adaln_chunk(gctx & g, ggml_tensor * m, int i) {
    const int64_t n_embd = g.m->hp.n_embd;
    return ggml_view_3d(g.ctx, m, n_embd, 1, m->ne[1], n_embd * 4, m->nb[1], (size_t) i * n_embd * 4);
}

ggml_tensor * adaln(gctx & g, ggml_tensor * c, const std::string & pfx) {
    return linear(g, ggml_silu(g.ctx, c), pfx);
}

ggml_tensor * dit_block(gctx & g, ggml_tensor * x, ggml_tensor * c, int idx, ggml_tensor * mask) {
    const oasis_hparams & hp = g.m->hp;
    const std::string pfx = "dit.blocks." + std::to_string(idx);

    ggml_tensor * s = adaln(g, c, pfx + ".s_adaLN_modulation.1");
    ggml_tensor * y = modulate(g, ggml_norm(g.ctx, x, hp.norm_eps), adaln_chunk(g, s, 0), adaln_chunk(g, s, 1));
    y = attention(g, y, pfx + ".s_attn", false, nullptr);
    if (idx == 0) {
        mark(g, y, "blocks.00.s_attn");
    }
    x = ggml_add(g.ctx, x, ggml_mul(g.ctx, y, adaln_chunk(g, s, 2)));
    y = modulate(g, ggml_norm(g.ctx, x, hp.norm_eps), adaln_chunk(g, s, 3), adaln_chunk(g, s, 4));
    y = mlp(g, y, pfx + ".s_mlp");
    if (idx == 0) {
        mark(g, y, "blocks.00.s_mlp");
    }
    x = ggml_add(g.ctx, x, ggml_mul(g.ctx, y, adaln_chunk(g, s, 5)));

    ggml_tensor * t = adaln(g, c, pfx + ".t_adaLN_modulation.1");
    y = modulate(g, ggml_norm(g.ctx, x, hp.norm_eps), adaln_chunk(g, t, 0), adaln_chunk(g, t, 1));
    y = attention(g, y, pfx + ".t_attn", true, mask);
    if (idx == 0) {
        mark(g, y, "blocks.00.t_attn");
    }
    x = ggml_add(g.ctx, x, ggml_mul(g.ctx, y, adaln_chunk(g, t, 2)));
    y = modulate(g, ggml_norm(g.ctx, x, hp.norm_eps), adaln_chunk(g, t, 3), adaln_chunk(g, t, 4));
    y = mlp(g, y, pfx + ".t_mlp");
    if (idx == 0) {
        mark(g, y, "blocks.00.t_mlp");
    }
    x = ggml_add(g.ctx, x, ggml_mul(g.ctx, y, adaln_chunk(g, t, 5)));
    return x;
}

// Conv2d(16, 1024, 2, 2) with stride 2 is a plain matmul on the 64 wide patch vector.
// The K index is pair * in_channels + channel, which is the order of the concat below.
ggml_tensor * patch_embed(gctx & g, ggml_tensor * x, int64_t T) {
    const oasis_hparams & hp = g.m->hp;
    const int64_t c  = hp.n_in_ch;
    const int64_t ps = hp.patch_size;
    const int64_t gh = hp.latent_h / ps;
    const int64_t gw = hp.latent_w / ps;

    std::vector<ggml_tensor *> parts;
    parts.reserve(ps * ps);
    for (int64_t kh = 0; kh < ps; ++kh) {
        for (int64_t kw = 0; kw < ps; ++kw) {
            const size_t off = (size_t) (c * kh + c * hp.latent_h * kw) * 4;
            // token order is h * gw + w, so the w axis must come first
            parts.push_back(ggml_view_4d(g.ctx, x, c, gw, gh, T,
                    x->nb[2] * ps, x->nb[1] * ps, x->nb[3], off));
        }
    }
    ggml_tensor * patches = parts[0];
    for (size_t i = 1; i < parts.size(); ++i) {
        patches = ggml_concat(g.ctx, patches, parts[i], 0);
    }
    patches = ggml_reshape_3d(g.ctx, patches, c * ps * ps, gh * gw, T);
    mark(g, patches, "patches");
    return patches;
}

void build_dit(oasis_model * m, oasis_dit_window * w, bool capture) {
    const oasis_hparams & hp = m->hp;
    const int64_t T = w->n_frames;

    std::vector<ggml_tensor *> extra_outputs;
    gctx g = { m, w->ctx, capture, &w->capture, &extra_outputs };

    w->in_x       = ggml_new_tensor_4d(w->ctx, GGML_TYPE_F32, hp.n_in_ch, hp.latent_h, hp.latent_w, T);
    w->in_tfreq   = ggml_new_tensor_2d(w->ctx, GGML_TYPE_F32, hp.freq_dim, T);
    w->in_actions = ggml_new_tensor_2d(w->ctx, GGML_TYPE_F32, hp.n_ext_cond, T);
    w->in_mask    = ggml_new_tensor_2d(w->ctx, GGML_TYPE_F16, T, T);
    ggml_set_name(w->in_x, "in_x");
    ggml_set_name(w->in_tfreq, "in_tfreq");
    ggml_set_name(w->in_actions, "in_actions");
    ggml_set_name(w->in_mask, "in_mask");
    ggml_set_input(w->in_x);
    ggml_set_input(w->in_tfreq);
    ggml_set_input(w->in_actions);
    ggml_set_input(w->in_mask);

    ggml_tensor * x = patch_embed(g, w->in_x, T);
    x = linear(g, x, "dit.x_embedder.proj");
    mark(g, x, "x_embedder");

    ggml_tensor * c = linear(g, w->in_tfreq, "dit.t_embedder.mlp.0");
    c = ggml_silu(w->ctx, c);
    c = linear(g, c, "dit.t_embedder.mlp.2");
    mark(g, c, "t_embedder");

    ggml_tensor * ec = linear(g, w->in_actions, "dit.external_cond");
    mark(g, ec, "external_cond");
    c = ggml_add(w->ctx, c, ec);

    for (int i = 0; i < (int) hp.n_block; ++i) {
        x = dit_block(g, x, c, i, w->in_mask);
        char name[32];
        snprintf(name, sizeof(name), "blocks.%02d", i);
        mark(g, x, name);
    }

    ggml_tensor * fin = adaln(g, c, "dit.final_layer.adaLN_modulation.1");
    ggml_tensor * y = modulate(g, ggml_norm(w->ctx, x, hp.norm_eps), adaln_chunk(g, fin, 0), adaln_chunk(g, fin, 1));
    y = linear(g, y, "dit.final_layer.linear");
    mark(g, y, "final_layer");

    w->out_v = y;
    ggml_set_name(w->out_v, "v");
    ggml_build_forward_expand(w->gf, w->out_v);
    for (ggml_tensor * t : extra_outputs) {
        ggml_build_forward_expand(w->gf, t);
    }
}

void fill_constants(oasis_model * m, oasis_dit_window * w) {
    const oasis_hparams & hp = m->hp;
    const int64_t T = w->n_frames;

    // causal mask, f16, [n_kv, n_q]: 0 keeps, -inf drops
    std::vector<ggml_fp16_t> mask((size_t) T * T);
    for (int64_t iq = 0; iq < T; ++iq) {
        for (int64_t ikv = 0; ikv < T; ++ikv) {
            mask[(size_t) iq * T + ikv] = ggml_fp32_to_fp16(ikv <= iq ? 0.0f : -INFINITY);
        }
    }
    ggml_backend_tensor_set(w->in_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
}

} // namespace

// The scheduler would expand one HTP node to every neighbour the HTP backend supports, so
// every node gets an explicit backend here. One op class at a time is the point of the gate.
// A 2x2 matmul is a rotation, not a gemm: the DSP runs it as a full gemm and 64 of them cost
// more than every real matmul in the graph, so they stay on the cpu.
static bool htp_matmul(const oasis_model * m, const ggml_tensor * node) {
    if (node->op != GGML_OP_MUL_MAT || !ggml_backend_supports_op(m->backend_htp, node)) {
        return false;
    }
    return node->src[0]->ne[0] >= 16;
}

// Plan matmul keeps the gate of W3 to W6. A mask gives the DSP one op class more, so a block is
// one dispatch instead of one per matmul, and only the ops the DSP rejects stay on the cpu.
// Bits: 0 matmul, 1 norm family, 2 binary, 3 unary, 4 rope, 5 concat, 6 cont and cpy,
// 7 everything else, 8 the 2x2 rotation matmuls as well.
static int op_class_bit(const ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
            return 1 << 1;
        case GGML_OP_MUL:
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_DIV:
            return 1 << 2;
        case GGML_OP_UNARY:
            return 1 << 3;
        case GGML_OP_ROPE:
            return 1 << 4;
        case GGML_OP_CONCAT:
            return 1 << 5;
        case GGML_OP_CONT:
        case GGML_OP_CPY:
            return 1 << 6;
        default:
            return 1 << 7;
    }
}

static bool htp_node(const oasis_model * m, const ggml_tensor * node) {
    if (m->htp_plan == 0) {
        return htp_matmul(m, node);
    }
    if (node->op == GGML_OP_MUL_MAT) {
        if ((m->htp_plan & (1 << 0)) == 0) {
            return false;
        }
        if ((m->htp_plan & (1 << 8)) == 0 && node->src[0]->ne[0] < 16) {
            return false;
        }
        return ggml_backend_supports_op(m->backend_htp, node);
    }
    if ((m->htp_plan & op_class_bit(node)) == 0) {
        return false;
    }
    return ggml_backend_supports_op(m->backend_htp, node);
}

// Host side diagnosis of the plan: what the graph is made of, without a device.
static void dump_op_histogram(oasis_dit_window * w) {
    const int n = ggml_graph_n_nodes(w->gf);
    std::map<std::string, int> hist;
    for (int i = 0; i < n; ++i) {
        hist[ggml_op_name(ggml_graph_node(w->gf, i)->op)]++;
    }
    printf("oasis: graph %d nodes\n", n);
    for (const auto & kv : hist) {
        printf("oasis:   %-16s %4d\n", kv.first.c_str(), kv.second);
    }
}

static void place_dit_nodes(oasis_model * m, oasis_dit_window * w) {
    if (getenv("GGML_OASIS_PLAN_DUMP") != nullptr) {
        dump_op_histogram(w);
    }
    if (!m->htp_mm) {
        return;
    }
    const int n = ggml_graph_n_nodes(w->gf);
    int n_htp = 0;
    int n_run = 0;
    bool prev = false;
    for (int i = 0; i < n; ++i) {
        ggml_tensor * node = ggml_graph_node(w->gf, i);
        // A view aliases its source and computes nothing. It has to report the source backend, or
        // the scheduler takes the alias for a device tensor and skips the copy. The matmul plan
        // keeps the views on the cpu, which is where it always put them.
        if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
            const bool src_htp = m->htp_plan > 0 && node->view_src != nullptr &&
                ggml_backend_sched_get_tensor_backend(m->sched, node->view_src) == m->backend_htp;
            ggml_backend_sched_set_tensor_backend(m->sched, node, src_htp ? m->backend_htp : m->backend_cpu);
            continue;
        }
        const bool offload = htp_node(m, node);
        ggml_backend_sched_set_tensor_backend(m->sched, node, offload ? m->backend_htp : m->backend_cpu);
        n_htp += offload ? 1 : 0;
        n_run += (n_run == 0 || offload != prev) ? 1 : 0;
        prev = offload;
    }
    for (ggml_tensor * t : { w->in_x, w->in_tfreq, w->in_actions, w->in_cos_t, w->in_sin_t, w->in_mask }) {
        ggml_backend_sched_set_tensor_backend(m->sched, t, m->backend_cpu);
    }
    if (m->htp_plan > 0) {
        printf("oasis: htp nodes %d of %d (plan %#x, %d runs)\n", n_htp, n, m->htp_plan, n_run);
    } else {
        printf("oasis: htp matmul nodes %d of %d (%d runs)\n", n_htp, n, n_run);
    }
}

oasis_dit_window * oasis_dit_window_new(oasis_model * m, int32_t n_frames, bool capture) {
    if (n_frames < 1 || n_frames > OASIS_MAX_FRAMES) {
        throw std::runtime_error("oasis: window length out of range");
    }
    auto * w = new oasis_dit_window();
    w->n_frames = n_frames;

    ggml_init_params p = { 64u << 20, nullptr, true };
    w->ctx = ggml_init(p);
    if (w->ctx == nullptr) {
        delete w;
        throw std::runtime_error("oasis: failed to create the graph context");
    }
    w->gf = ggml_new_graph_custom(w->ctx, 16384, false);

    try {
        build_dit(m, w, capture);
    } catch (...) {
        oasis_dit_window_free(w);
        throw;
    }

    ggml_backend_sched_reset(m->sched);
    place_dit_nodes(m, w);
    if (!ggml_backend_sched_alloc_graph(m->sched, w->gf)) {
        oasis_dit_window_free(w);
        throw std::runtime_error("oasis: failed to allocate the graph");
    }
    fill_constants(m, w);
    return w;
}

void oasis_dit_window_free(oasis_dit_window * w) {
    if (w == nullptr) {
        return;
    }
    if (w->ctx != nullptr) {
        ggml_free(w->ctx);
    }
    delete w;
}

void oasis_dit_set_inputs(oasis_model *              m,
                          oasis_dit_window *         w,
                          const std::vector<float> & x,
                          const std::vector<float> & tfreq,
                          const std::vector<float> & actions) {
    const oasis_hparams & hp = m->hp;
    const int64_t T = w->n_frames;
    if ((int64_t) x.size() != (int64_t) hp.n_in_ch * hp.latent_h * hp.latent_w * T) {
        throw std::runtime_error("oasis: latent window size mismatch");
    }
    if ((int64_t) tfreq.size() != (int64_t) hp.freq_dim * T) {
        throw std::runtime_error("oasis: timestep embedding size mismatch");
    }
    if ((int64_t) actions.size() != (int64_t) hp.n_ext_cond * T) {
        throw std::runtime_error("oasis: action size mismatch");
    }
    ggml_backend_tensor_set(w->in_x, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(w->in_tfreq, tfreq.data(), 0, tfreq.size() * sizeof(float));
    ggml_backend_tensor_set(w->in_actions, actions.data(), 0, actions.size() * sizeof(float));
}

void oasis_dit_forward(oasis_model * m, oasis_dit_window * w) {
    const ggml_status status = ggml_backend_sched_graph_compute(m->sched, w->gf);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("oasis: graph compute failed");
    }
}
