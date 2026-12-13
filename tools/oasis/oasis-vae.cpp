#include "oasis.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

struct gctx {
    oasis_vae * v;
    ggml_context * ctx;
    bool capture;
    std::map<std::string, ggml_tensor *> * captured;
    std::vector<ggml_tensor *> * extra_outputs;
};

ggml_tensor * get_weight(gctx & g, const std::string & name) {
    auto it = g.v->w.find(name);
    if (it == g.v->w.end()) {
        throw std::runtime_error("oasis: missing vae weight " + name);
    }
    return it->second;
}

ggml_tensor * get_const(gctx & g, const char * name) {
    auto it = g.v->c.find(name);
    if (it == g.v->c.end()) {
        throw std::runtime_error(std::string("oasis: missing vae constant ") + name);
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
    return ggml_add(g.ctx, mm(g, w, x), b);
}

ggml_tensor * layernorm(gctx & g, ggml_tensor * x, const std::string & pfx) {
    ggml_tensor * y = ggml_norm(g.ctx, x, g.v->hp.norm_eps);
    y = ggml_mul(g.ctx, y, get_weight(g, pfx + ".weight"));
    return ggml_add(g.ctx, y, get_weight(g, pfx + ".bias"));
}

// apply_rotary_emb over the first head_dim/2 channels. The pair axis is ne0 of a two
// element view, so the rotation is one 2x2 matmul over it. Pairs past the turned half
// carry cos 1, sin 0 in the table, which leaves them exactly unchanged and avoids a split.
ggml_tensor * rope_apply(gctx & g, ggml_tensor * x) {
    const oasis_vae_hparams & hp = g.v->hp;
    const int64_t hd = hp.head_dim;
    const int64_t nt = hp.n_tokens();

    ggml_tensor * cos_t = get_const(g, "oasis.const.vae_rope_cos");
    ggml_tensor * sin_t = get_const(g, "oasis.const.vae_rope_sin");
    ggml_tensor * cos3 = ggml_view_3d(g.ctx, cos_t, hd, 1, nt, hd * 4, hd * 4, 0);
    ggml_tensor * sin3 = ggml_view_3d(g.ctx, sin_t, hd, 1, nt, hd * 4, hd * 4, 0);
    ggml_tensor * cos4 = ggml_view_4d(g.ctx, cos_t, 2, hd / 2, 1, nt, 8, hd * 4, hd * 4, 0);
    ggml_tensor * sin4 = ggml_view_4d(g.ctx, sin_t, 2, hd / 2, 1, nt, 8, hd * 4, hd * 4, 0);

    ggml_tensor * x2 = ggml_view_4d(g.ctx, x, 2, x->ne[0] / 2, x->ne[1], x->ne[2],
            x->nb[0] * 2, x->nb[1], x->nb[2], 0);
    ggml_tensor * rot = mm(g, get_const(g, "oasis.const.rot2"), x2);
    ggml_tensor * a = ggml_mul(g.ctx, x, cos3);
    ggml_tensor * b = ggml_reshape_3d(g.ctx, ggml_mul(g.ctx, rot, sin4), x->ne[0], x->ne[1], x->ne[2]);
    return ggml_add(g.ctx, a, b);
}

ggml_tensor * attention(gctx & g, ggml_tensor * x, const std::string & pfx) {
    const oasis_vae_hparams & hp = g.v->hp;
    const int64_t n_embd = hp.n_embd;
    const int64_t hd     = hp.head_dim;
    const int64_t nh     = hp.n_head;
    const int64_t nt     = hp.n_tokens();

    ggml_tensor * qkv = linear(g, x, pfx + ".qkv");
    ggml_tensor * q = ggml_view_3d(g.ctx, qkv, n_embd, nt, 1, qkv->nb[1], qkv->nb[1], 0);
    ggml_tensor * k = ggml_view_3d(g.ctx, qkv, n_embd, nt, 1, qkv->nb[1], qkv->nb[1], (size_t) n_embd * 4);
    ggml_tensor * v = ggml_view_3d(g.ctx, qkv, n_embd, nt, 1, qkv->nb[1], qkv->nb[1], (size_t) 2 * n_embd * 4);

    // the token stride is the packed qkv row, 3 * n_embd, not n_embd
    ggml_tensor * q3 = ggml_view_3d(g.ctx, q, hd, nh, nt, hd * 4, q->nb[1], 0);
    ggml_tensor * k3 = ggml_view_3d(g.ctx, k, hd, nh, nt, hd * 4, k->nb[1], 0);
    ggml_tensor * v3 = ggml_view_3d(g.ctx, v, hd, nh, nt, hd * 4, v->nb[1], 0);

    q3 = rope_apply(g, q3);
    k3 = rope_apply(g, k3);

    // one sequence per head, full attention over the token grid
    ggml_tensor * qf = ggml_view_4d(g.ctx, q3, hd, nt, nh, 1, q3->nb[2], hd * 4, 4, 0);
    ggml_tensor * kf = ggml_view_4d(g.ctx, k3, hd, nt, nh, 1, k3->nb[2], hd * 4, 4, 0);
    ggml_tensor * vf = ggml_view_4d(g.ctx, v3, hd, nt, nh, 1, v3->nb[2], hd * 4, 4, 0);

    const float scale = 1.0f / sqrtf((float) hd);
    ggml_tensor * a = ggml_flash_attn_ext(g.ctx, qf, kf, vf, nullptr, scale, 0.0f, 0.0f);

    // ggml creates the result as permute(0, 2, 1, 3) of q, so it is already
    // [head_dim, heads, tokens] and a plain reshape gives the reference head order.
    ggml_tensor * out = ggml_reshape_2d(g.ctx, a, n_embd, nt);
    return linear(g, out, pfx + ".proj");
}

ggml_tensor * mlp(gctx & g, ggml_tensor * x, const std::string & pfx) {
    ggml_tensor * h = linear(g, x, pfx + ".fc1");
    h = ggml_gelu_erf(g.ctx, h);
    return linear(g, h, pfx + ".fc2");
}

ggml_tensor * block(gctx & g, ggml_tensor * x, const std::string & pfx) {
    x = ggml_add(g.ctx, x, attention(g, layernorm(g, x, pfx + ".norm1"), pfx + ".attn"));
    x = ggml_add(g.ctx, x, mlp(g, layernorm(g, x, pfx + ".norm2"), pfx + ".mlp"));
    return x;
}

void build_encode(oasis_vae * v, oasis_vae_graph * g, bool capture) {
    const oasis_vae_hparams & hp = v->hp;
    std::vector<ggml_tensor *> extra_outputs;
    gctx c = { v, g->ctx, capture, &g->capture, &extra_outputs };

    g->in = ggml_new_tensor_4d(g->ctx, GGML_TYPE_F32, hp.n_in_ch, hp.image_h, hp.image_w, 1);
    ggml_set_name(g->in, "in_x");
    ggml_set_input(g->in);

    // patch embed: Conv2d(3, 1024, 20, 20) with stride 20, so the columns are the patches.
    // The weight keeps the conv order ic*KH*KW + kh*KW + kw, which is what im2col writes.
    ggml_tensor * kw = get_weight(c, "vae.patch_embed.proj.weight");
    ggml_tensor * k4 = ggml_view_4d(g->ctx, kw, hp.patch_size, hp.patch_size, hp.n_in_ch, hp.n_embd,
            hp.patch_size * 4, hp.patch_dim() * 4, hp.patch_dim() * 4, 0);
    // im2col wants the image as [width, height, channels, batch], so the channel innermost
    // input needs one explicit transpose here. It is the only place the two orders meet.
    ggml_tensor * img = ggml_cont(g->ctx, ggml_permute(g->ctx, g->in, 2, 1, 0, 3));
    ggml_tensor * cols = ggml_im2col(g->ctx, k4, img,
            hp.patch_size, hp.patch_size, 0, 0, 1, 1, true, GGML_TYPE_F32);
    cols = ggml_reshape_2d(g->ctx, cols, hp.patch_dim(), hp.n_tokens());
    ggml_tensor * x = linear(c, cols, "vae.patch_embed.proj");
    mark(c, x, "patch_embed");

    for (int i = 0; i < (int) hp.n_enc_block; ++i) {
        x = block(c, x, "vae.encoder." + std::to_string(i));
        mark(c, x, "encoder." + std::to_string(i));
    }
    x = layernorm(c, x, "vae.enc_norm");
    mark(c, x, "enc_norm");

    ggml_tensor * moments = linear(c, x, "vae.quant_conv");
    mark(c, moments, "moments");
    ggml_tensor * mean = ggml_cont(g->ctx, ggml_view_2d(g->ctx, moments, hp.latent_dim, hp.n_tokens(),
            moments->nb[1], 0));
    mark(c, mean, "mean");

    g->out = mean;
    ggml_set_name(g->out, "mean_out");
    ggml_build_forward_expand(g->gf, g->out);
    for (ggml_tensor * t : extra_outputs) {
        ggml_build_forward_expand(g->gf, t);
    }
}

void build_decode(oasis_vae * v, oasis_vae_graph * g, bool capture) {
    const oasis_vae_hparams & hp = v->hp;
    std::vector<ggml_tensor *> extra_outputs;
    gctx c = { v, g->ctx, capture, &g->capture, &extra_outputs };

    g->in = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hp.latent_dim, hp.n_tokens());
    ggml_set_name(g->in, "in_z");
    ggml_set_input(g->in);

    ggml_tensor * x = linear(c, g->in, "vae.post_quant_conv");
    mark(c, x, "post_quant");

    for (int i = 0; i < (int) hp.n_dec_block; ++i) {
        x = block(c, x, "vae.decoder." + std::to_string(i));
        mark(c, x, "decoder." + std::to_string(i));
    }
    x = layernorm(c, x, "vae.dec_norm");
    mark(c, x, "dec_norm");

    x = linear(c, x, "vae.predictor");
    mark(c, x, "predictor");

    g->out = x;
    ggml_set_name(g->out, "pred_out");
    ggml_build_forward_expand(g->gf, g->out);
    for (ggml_tensor * t : extra_outputs) {
        ggml_build_forward_expand(g->gf, t);
    }
}

oasis_vae_graph * graph_new(oasis_vae * v, bool capture, bool encode) {
    auto * g = new oasis_vae_graph();

    ggml_init_params p = { 64u << 20, nullptr, true };
    g->ctx = ggml_init(p);
    if (g->ctx == nullptr) {
        delete g;
        throw std::runtime_error("oasis: failed to create the vae graph context");
    }
    g->gf = ggml_new_graph_custom(g->ctx, 16384, false);

    try {
        if (encode) {
            build_encode(v, g, capture);
        } else {
            build_decode(v, g, capture);
        }
    } catch (...) {
        oasis_vae_graph_free(g);
        throw;
    }

    ggml_backend_sched_reset(v->sched);
    if (!ggml_backend_sched_alloc_graph(v->sched, g->gf)) {
        oasis_vae_graph_free(g);
        throw std::runtime_error("oasis: failed to allocate the vae graph");
    }
    return g;
}

} // namespace

// Compare the recomputed axial table with the reference buffer. The reference stores
// angles as [seq_h, seq_w, head_dim/2] with each frequency duplicated in a pair, and only
// the first head_dim/2 channels turn; the port stores cos and sin for every pair.
void oasis_vae_check_rope(const oasis_vae * v, const std::vector<float> & ref_angle,
                          double & max_abs, int64_t & n_bad) {
    const oasis_vae_hparams & hp = v->hp;
    const int64_t sh = hp.seq_h();
    const int64_t sw = hp.seq_w();
    const int64_t hd = hp.head_dim;
    const int64_t turned = hp.n_rope_pairs();
    max_abs = 0.0;
    n_bad = 0;
    if ((int64_t) ref_angle.size() != sh * sw * hd / 2) {
        throw std::runtime_error("oasis: reference rope table size mismatch");
    }
    for (int64_t tok = 0; tok < sh * sw; ++tok) {
        const int64_t h = tok / sw;
        const int64_t w = tok % sw;
        for (int64_t pair = 0; pair < hd / 2; ++pair) {
            const float angle = pair < turned ? ref_angle[(size_t) ((h * sw + w) * (hd / 2) + 2 * pair)] : 0.0f;
            const double dc = std::fabs(v->rope_cos[(size_t) (2 * pair + hd * tok)] - std::cos((double) angle));
            const double ds = std::fabs(v->rope_sin[(size_t) (2 * pair + hd * tok)] - std::sin((double) angle));
            // the reference builds its positions with a float32 linspace, which differs from
            // the exact value by about one ulp; at 288 * pi that moves the angle by 2e-5, so
            // compare relative to the magnitude and keep the cosine tolerance honest
            const float  mag = std::fabs(angle);
            const double tol = 1e-6 * (double) std::max(1.0f, mag);
            max_abs = std::max(max_abs, std::max(dc, ds));
            if (dc > tol || ds > tol) {
                ++n_bad;
            }
        }
    }
}

oasis_vae_graph * oasis_vae_encode_new(oasis_vae * v, bool capture) {
    return graph_new(v, capture, true);
}

oasis_vae_graph * oasis_vae_decode_new(oasis_vae * v, bool capture) {
    return graph_new(v, capture, false);
}

void oasis_vae_graph_free(oasis_vae_graph * g) {
    if (g == nullptr) {
        return;
    }
    if (g->ctx != nullptr) {
        ggml_free(g->ctx);
    }
    delete g;
}

void oasis_vae_forward(oasis_vae * v, oasis_vae_graph * g) {
    if (oasis_profile_enabled()) {
        if (ggml_backend_sched_get_n_backends(v->sched) != 1) {
            throw std::runtime_error("oasis: op profile needs a cpu only scheduler");
        }
        oasis_profile_graph(v->backend_cpu, g->gf);
        return;
    }
    const ggml_status status = ggml_backend_sched_graph_compute(v->sched, g->gf);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("oasis: vae graph compute failed");
    }
}

void oasis_vae_image_to_graph(const oasis_vae_hparams & hp, const std::vector<float> & in, std::vector<float> & out) {
    const int64_t C = hp.n_in_ch, H = hp.image_h, W = hp.image_w;
    if ((int64_t) in.size() != C * H * W) {
        throw std::runtime_error("oasis: image size mismatch");
    }
    out.resize(in.size());
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                out[(size_t) (c + C * (h + H * w))] = in[(size_t) ((c * H + h) * W + w)];
            }
        }
    }
}

void oasis_vae_image_from_graph(const oasis_vae_hparams & hp, const std::vector<float> & in, std::vector<float> & out) {
    const int64_t C = hp.n_in_ch, H = hp.image_h, W = hp.image_w;
    if ((int64_t) in.size() != C * H * W) {
        throw std::runtime_error("oasis: image size mismatch");
    }
    out.resize(in.size());
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                out[(size_t) ((c * H + h) * W + w)] = in[(size_t) (c + C * (h + H * w))];
            }
        }
    }
}

void oasis_vae_latent_to_tokens(const oasis_vae_hparams & hp, const std::vector<float> & in, std::vector<float> & out) {
    const int64_t L = hp.latent_dim, H = hp.seq_h(), W = hp.seq_w();
    if ((int64_t) in.size() != L * H * W) {
        throw std::runtime_error("oasis: latent size mismatch");
    }
    out.resize(in.size());
    for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
            for (int64_t c = 0; c < L; ++c) {
                out[(size_t) (c + L * (h * W + w))] = in[(size_t) (c + L * (h + H * w))];
            }
        }
    }
}

void oasis_vae_latent_from_tokens(const oasis_vae_hparams & hp, const std::vector<float> & in, std::vector<float> & out) {
    const int64_t L = hp.latent_dim, H = hp.seq_h(), W = hp.seq_w();
    if ((int64_t) in.size() != L * H * W) {
        throw std::runtime_error("oasis: latent size mismatch");
    }
    out.resize(in.size());
    for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
            for (int64_t c = 0; c < L; ++c) {
                out[(size_t) (c + L * (h + H * w))] = in[(size_t) (c + L * (h * W + w))];
            }
        }
    }
}

void oasis_vae_unpatchify(const oasis_vae_hparams & hp, const std::vector<float> & pred, std::vector<float> & out) {
    const int64_t C  = hp.n_in_ch;
    const int64_t ps = hp.patch_size;
    const int64_t sh = hp.seq_h();
    const int64_t sw = hp.seq_w();
    if ((int64_t) pred.size() != C * ps * ps * sh * sw) {
        throw std::runtime_error("oasis: unpatchify size mismatch");
    }
    out.assign((size_t) hp.image_h * hp.image_w * C, 0.0f);
    for (int64_t h = 0; h < sh; ++h) {
        for (int64_t w = 0; w < sw; ++w) {
            const int64_t tok = h * sw + w;
            for (int64_t j = 0; j < C * ps * ps; ++j) {
                const int64_t c  = j / (ps * ps);
                const int64_t ph = (j / ps) % ps;
                const int64_t pw = j % ps;
                out[(size_t) ((c * hp.image_h + (h * ps + ph)) * hp.image_w + (w * ps + pw))] =
                    pred[(size_t) (j + C * ps * ps * tok)];
            }
        }
    }
}

bool oasis_vae_layout_selftest(const oasis_vae_hparams & hp, std::string & err) {
    const int64_t C = hp.n_in_ch, H = hp.image_h, W = hp.image_w;
    const int64_t L = hp.latent_dim, SH = hp.seq_h(), SW = hp.seq_w();

    std::vector<float> img((size_t) C * H * W);
    for (size_t i = 0; i < img.size(); ++i) {
        img[i] = (float) i;
    }
    std::vector<float> a, b;
    oasis_vae_image_to_graph(hp, img, a);
    oasis_vae_image_from_graph(hp, a, b);
    for (size_t i = 0; i < img.size(); ++i) {
        if (img[i] != b[i]) {
            err = "image round trip differs at index " + std::to_string(i);
            return false;
        }
    }
    // index identity: the value at graph index c + C*(h + H*w) must be numpy (c,h,w)
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t h = 0; h < H; h += 17) {
            for (int64_t w = 0; w < W; w += 23) {
                const size_t gi = (size_t) (c + C * (h + H * w));
                const size_t ni = (size_t) ((c * H + h) * W + w);
                if (a[gi] != img[ni]) {
                    err = "image index identity differs at c=" + std::to_string(c) +
                          " h=" + std::to_string(h) + " w=" + std::to_string(w);
                    return false;
                }
            }
        }
    }

    std::vector<float> lat((size_t) L * SH * SW);
    for (size_t i = 0; i < lat.size(); ++i) {
        lat[i] = (float) i;
    }
    oasis_vae_latent_to_tokens(hp, lat, a);
    oasis_vae_latent_from_tokens(hp, a, b);
    for (size_t i = 0; i < lat.size(); ++i) {
        if (lat[i] != b[i]) {
            err = "latent round trip differs at index " + std::to_string(i);
            return false;
        }
    }
    for (int64_t h = 0; h < SH; ++h) {
        for (int64_t w = 0; w < SW; ++w) {
            for (int64_t c = 0; c < L; ++c) {
                const size_t ti = (size_t) (c + L * (h * SW + w));
                const size_t gi = (size_t) (c + L * (h + SH * w));
                if (a[ti] != lat[gi]) {
                    err = "latent index identity differs at h=" + std::to_string(h) + " w=" + std::to_string(w);
                    return false;
                }
            }
        }
    }

    const int64_t pd = C * hp.patch_size * hp.patch_size;
    std::vector<float> pred((size_t) pd * SH * SW);
    for (int64_t tok = 0; tok < SH * SW; ++tok) {
        for (int64_t j = 0; j < pd; ++j) {
            pred[(size_t) (j + pd * tok)] = (float) (j + pd * tok);
        }
    }
    oasis_vae_unpatchify(hp, pred, b);
    for (int64_t h = 0; h < SH; ++h) {
        for (int64_t w = 0; w < SW; ++w) {
            for (int64_t ph = 0; ph < hp.patch_size; ++ph) {
                for (int64_t pw = 0; pw < hp.patch_size; ++pw) {
                    for (int64_t c = 0; c < C; ++c) {
                        const int64_t j = c * hp.patch_size * hp.patch_size + ph * hp.patch_size + pw;
                        const int64_t tok = h * SW + w;
                        const size_t oi = (size_t) ((c * hp.image_h + (h * hp.patch_size + ph)) * hp.image_w +
                                                    (w * hp.patch_size + pw));
                        if (b[oi] != pred[(size_t) (j + pd * tok)]) {
                            err = "unpatchify differs at h=" + std::to_string(h) + " w=" + std::to_string(w) +
                                  " c=" + std::to_string(c);
                            return false;
                        }
                    }
                }
            }
        }
    }
    return true;
}
