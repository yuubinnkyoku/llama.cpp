#include "oasis.h"

#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

static uint32_t meta_u32(const gguf_context * g, const char * key) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) {
        throw std::runtime_error(std::string("oasis: missing metadata key ") + key);
    }
    return gguf_get_val_u32(g, id);
}

static float meta_f32(const gguf_context * g, const char * key) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) {
        throw std::runtime_error(std::string("oasis: missing metadata key ") + key);
    }
    return gguf_get_val_f32(g, id);
}

static std::string meta_str(const gguf_context * g, const char * key) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) {
        return std::string();
    }
    return gguf_get_val_str(g, id);
}

static void read_hparams(oasis_model * m, const gguf_context * g) {
    oasis_hparams & hp = m->hp;
    hp.n_block         = meta_u32(g, "oasis.dit.block_count");
    hp.n_embd          = meta_u32(g, "oasis.dit.embedding_length");
    hp.n_ff            = meta_u32(g, "oasis.dit.feed_forward_length");
    hp.n_head          = meta_u32(g, "oasis.dit.attention.head_count");
    hp.head_dim        = meta_u32(g, "oasis.dit.attention.head_dim");
    hp.patch_size      = meta_u32(g, "oasis.dit.patch_size");
    hp.n_in_ch         = meta_u32(g, "oasis.dit.in_channels");
    hp.latent_h        = meta_u32(g, "oasis.dit.latent_height");
    hp.latent_w        = meta_u32(g, "oasis.dit.latent_width");
    hp.n_ext_cond      = meta_u32(g, "oasis.dit.external_cond_dim");
    hp.freq_dim        = meta_u32(g, "oasis.dit.timestep.frequency_embedding_size");
    hp.max_period      = meta_u32(g, "oasis.dit.timestep.max_period");
    hp.n_spatial_freq  = meta_u32(g, "oasis.dit.rope.spatial.freq_count");
    hp.n_temporal_freq = meta_u32(g, "oasis.dit.rope.temporal.freq_count");
    hp.norm_eps        = meta_f32(g, "oasis.dit.layer_norm_epsilon");

    if (hp.n_head * hp.head_dim != hp.n_embd) {
        throw std::runtime_error("oasis: head_count * head_dim != embedding_length");
    }
    if (hp.patch_size == 0 || hp.n_in_ch == 0) {
        throw std::runtime_error("oasis: patch_size and in_channels must be nonzero");
    }
    if (hp.n_spatial_freq * 2 != hp.head_dim / 2 || hp.n_temporal_freq * 2 != hp.head_dim) {
        throw std::runtime_error("oasis: rope frequency counts do not match head_dim");
    }
}

static void load_tensor_data(oasis_model * m, const char * path, const gguf_context * g) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        throw std::runtime_error(std::string("oasis: cannot open ") + path);
    }
    const size_t data_off = gguf_get_data_offset(g);
    std::vector<uint8_t> stage(4u << 20);

    const int64_t n_tensor = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < n_tensor; ++i) {
        const char * name = gguf_get_tensor_name(g, i);
        auto it = m->w.find(name);
        if (it == m->w.end()) {
            throw std::runtime_error(std::string("oasis: tensor not created: ") + name);
        }
        ggml_tensor * t = it->second;
        const size_t nbytes = ggml_nbytes(t);
        fin.seekg((std::streamoff) (data_off + gguf_get_tensor_offset(g, i)), std::ios::beg);
        if (!fin) {
            throw std::runtime_error(std::string("oasis: seek failed for ") + name);
        }
        size_t done = 0;
        while (done < nbytes) {
            const size_t chunk = std::min(stage.size(), nbytes - done);
            fin.read(reinterpret_cast<char *>(stage.data()), (std::streamsize) chunk);
            if (!fin) {
                throw std::runtime_error(std::string("oasis: short read for ") + name);
            }
            ggml_backend_tensor_set(t, stage.data(), done, chunk);
            done += chunk;
        }
    }
}

static void read_rope_freqs(oasis_model * m) {
    const char * names[2] = { "dit.spatial_rotary_emb.freqs", "dit.temporal_rotary_emb.freqs" };
    std::vector<float> * dst[2] = { &m->rope_freq_spatial, &m->rope_freq_temporal };
    for (int i = 0; i < 2; ++i) {
        auto it = m->w.find(names[i]);
        if (it == m->w.end()) {
            throw std::runtime_error(std::string("oasis: missing ") + names[i]);
        }
        const ggml_tensor * t = it->second;
        if (t->type != GGML_TYPE_F32) {
            throw std::runtime_error(std::string("oasis: ") + names[i] + " must be f32");
        }
        dst[i]->resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, dst[i]->data(), 0, ggml_nbytes(t));
    }
}

// The reference applies rope with rotate_half pairs. In the DiT graph the rotated chunk
// is viewed as [2, n_embd/2, tokens, frames], so r (even/odd) is ne0 and a pair index is
// j1 = pair + (head_dim/2) * head. Tensor index is r + 2 * j1 + n_embd * token.
static void build_rope_tables(oasis_model * m) {
    const oasis_hparams & hp = m->hp;
    const uint32_t gh = hp.latent_h / hp.patch_size;
    const uint32_t gw = hp.latent_w / hp.patch_size;
    const uint32_t npair = hp.head_dim / 2;
    const uint32_t half_embd = hp.n_embd / 2;
    const size_t   stride_tok = hp.n_embd;

    const size_t n_spatial = (size_t) 2 * half_embd * hp.n_tokens();
    const size_t n_temporal = (size_t) 2 * half_embd * OASIS_MAX_FRAMES;
    m->rope_cos_spatial.assign(n_spatial, 1.0f);
    m->rope_sin_spatial.assign(n_spatial, 0.0f);

    auto * cos_t = m->c.at("oasis.const.cos_temporal");
    auto * sin_t = m->c.at("oasis.const.sin_temporal");
    std::vector<float> cos_temporal(n_temporal, 1.0f);
    std::vector<float> sin_temporal(n_temporal, 0.0f);

    for (uint32_t tok = 0; tok < hp.n_tokens(); ++tok) {
        const uint32_t iy = tok / gw;
        const uint32_t ix = tok % gw;
        const float pos_y = gh > 1 ? -1.0f + 2.0f * (float) iy / (float) (gh - 1) : -1.0f;
        const float pos_x = gw > 1 ? -1.0f + 2.0f * (float) ix / (float) (gw - 1) : -1.0f;
        for (uint32_t j1 = 0; j1 < half_embd; ++j1) {
            const uint32_t pair = j1 % npair;
            const bool     use_y = pair < hp.n_spatial_freq;
            const float    freq  = m->rope_freq_spatial[use_y ? pair : pair - hp.n_spatial_freq];
            const float    pos   = use_y ? pos_y : pos_x;
            const float    ang   = pos * freq;
            const size_t   base  = (size_t) stride_tok * tok + 2 * j1;
            m->rope_cos_spatial[base + 0] = m->rope_cos_spatial[base + 1] = cosf(ang);
            m->rope_sin_spatial[base + 0] = m->rope_sin_spatial[base + 1] = sinf(ang);
        }
    }

    for (uint32_t t = 0; t < (uint32_t) OASIS_MAX_FRAMES; ++t) {
        for (uint32_t j1 = 0; j1 < half_embd; ++j1) {
            const uint32_t pair = j1 % npair;
            const float    ang  = (float) t * m->rope_freq_temporal[pair];
            const size_t   base = (size_t) stride_tok * t + 2 * j1;
            cos_temporal[base + 0] = cos_temporal[base + 1] = cosf(ang);
            sin_temporal[base + 0] = sin_temporal[base + 1] = sinf(ang);
        }
    }

    ggml_backend_tensor_set(m->c.at("oasis.const.cos_spatial"), m->rope_cos_spatial.data(), 0, m->rope_cos_spatial.size() * sizeof(float));
    ggml_backend_tensor_set(m->c.at("oasis.const.sin_spatial"), m->rope_sin_spatial.data(), 0, m->rope_sin_spatial.size() * sizeof(float));
    ggml_backend_tensor_set(cos_t, cos_temporal.data(), 0, cos_temporal.size() * sizeof(float));
    ggml_backend_tensor_set(sin_t, sin_temporal.data(), 0, sin_temporal.size() * sizeof(float));
}

static void build_constants(oasis_model * m) {
    const oasis_hparams & hp = m->hp;
    const int64_t half_embd = hp.n_embd / 2;

    ggml_init_params p = { 16 * ggml_tensor_overhead(), nullptr, true };
    m->ctx_c = ggml_init(p);
    if (m->ctx_c == nullptr) {
        throw std::runtime_error("oasis: failed to create the constants context");
    }

    struct { const char * name; ggml_tensor * t; } defs[] = {
        { "oasis.const.rot2",          ggml_new_tensor_2d(m->ctx_c, GGML_TYPE_F32, 2, 2) },
        { "oasis.const.ones",          ggml_new_tensor_1d(m->ctx_c, GGML_TYPE_F32, 1) },
        { "oasis.const.cos_spatial",   ggml_new_tensor_4d(m->ctx_c, GGML_TYPE_F32, 2, half_embd, hp.n_tokens(), 1) },
        { "oasis.const.sin_spatial",   ggml_new_tensor_4d(m->ctx_c, GGML_TYPE_F32, 2, half_embd, hp.n_tokens(), 1) },
        { "oasis.const.cos_temporal",  ggml_new_tensor_4d(m->ctx_c, GGML_TYPE_F32, 2, half_embd, 1, OASIS_MAX_FRAMES) },
        { "oasis.const.sin_temporal",  ggml_new_tensor_4d(m->ctx_c, GGML_TYPE_F32, 2, half_embd, 1, OASIS_MAX_FRAMES) },
    };
    for (auto & d : defs) {
        ggml_set_name(d.t, d.name);
        m->c[d.name] = d.t;
    }

    m->buf_c = ggml_backend_alloc_ctx_tensors(m->ctx_c, m->backend_cpu);
    if (m->buf_c == nullptr) {
        throw std::runtime_error("oasis: failed to allocate the constants buffer");
    }
    const float rot2[4] = { 0.0f, -1.0f, 1.0f, 0.0f };
    const float ones[1] = { 1.0f };
    ggml_backend_tensor_set(m->c["oasis.const.rot2"], rot2, 0, sizeof(rot2));
    ggml_backend_tensor_set(m->c["oasis.const.ones"], ones, 0, sizeof(ones));
}

oasis_model * oasis_model_load(const char * path) {
    ggml_backend_load_all();

    auto * m = new oasis_model();

    ggml_context * ctx_w = nullptr;
    gguf_init_params params;
    params.no_alloc = true;
    params.ctx      = &ctx_w;
    gguf_context * g = gguf_init_from_file(path, params);
    if (g == nullptr) {
        delete m;
        throw std::runtime_error(std::string("oasis: failed to read gguf ") + path);
    }

    try {
        m->ctx_w   = ctx_w;
        m->name    = meta_str(g, "general.name");
        m->variant = meta_str(g, "oasis.variant");
        read_hparams(m, g);

        for (ggml_tensor * t = ggml_get_first_tensor(ctx_w); t != nullptr; t = ggml_get_next_tensor(ctx_w, t)) {
            m->w[t->name] = t;
        }

        m->backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (m->backend_cpu == nullptr) {
            throw std::runtime_error("oasis: failed to init the CPU backend");
        }
        m->buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, m->backend_cpu);
        if (m->buf_w == nullptr) {
            throw std::runtime_error("oasis: failed to allocate the weight buffer");
        }
        ggml_backend_buffer_set_usage(m->buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        load_tensor_data(m, path, g);

        std::vector<ggml_backend_t>             backends = { m->backend_cpu };
        std::vector<ggml_backend_buffer_type_t> bufts;
        for (auto * b : backends) {
            bufts.push_back(ggml_backend_get_default_buffer_type(b));
        }
        m->sched = ggml_backend_sched_new(backends.data(), bufts.data(), (int) backends.size(), 8192, false, false);
        if (m->sched == nullptr) {
            throw std::runtime_error("oasis: failed to create the scheduler");
        }

        read_rope_freqs(m);
        build_constants(m);
        build_rope_tables(m);
    } catch (...) {
        gguf_free(g);
        oasis_model_free(m);
        throw;
    }

    gguf_free(g);
    return m;
}

void oasis_model_free(oasis_model * m) {
    if (m == nullptr) {
        return;
    }
    if (m->sched != nullptr) {
        ggml_backend_sched_free(m->sched);
    }
    if (m->buf_c != nullptr) {
        ggml_backend_buffer_free(m->buf_c);
    }
    if (m->ctx_c != nullptr) {
        ggml_free(m->ctx_c);
    }
    if (m->buf_w != nullptr) {
        ggml_backend_buffer_free(m->buf_w);
    }
    if (m->ctx_w != nullptr) {
        ggml_free(m->ctx_w);
    }
    if (m->backend_cpu != nullptr) {
        ggml_backend_free(m->backend_cpu);
    }
    delete m;
}

void oasis_tensor_get(const ggml_tensor * t, std::vector<float> & out) {
    if (t->type != GGML_TYPE_F32) {
        throw std::runtime_error("oasis: tensor is not f32");
    }
    out.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
}

void oasis_timestep_freq(const oasis_hparams & hp, const float * t, int32_t n, std::vector<float> & out) {
    const uint32_t half = hp.freq_dim / 2;
    out.resize((size_t) hp.freq_dim * n);
    for (int32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < half; ++j) {
            const float f = expf(-logf((float) hp.max_period) * (float) j / (float) half);
            const float a = t[i] * f;
            out[(size_t) hp.freq_dim * i + j]        = cosf(a);
            out[(size_t) hp.freq_dim * i + half + j] = sinf(a);
        }
    }
}

// v [out_dim, tokens, T] -> (in_ch, latent_h, latent_w, T), reference patch order
void oasis_dit_unpatchify(const oasis_hparams & hp, const std::vector<float> & v, int32_t T, std::vector<float> & out) {
    const int64_t C  = hp.n_in_ch;
    const int64_t ps = hp.patch_size;
    const int64_t gh = hp.latent_h / ps;
    const int64_t gw = hp.latent_w / ps;
    const int64_t p  = gh * gw;
    if ((int64_t) v.size() != C * ps * ps * p * T) {
        throw std::runtime_error("oasis: unpatchify size mismatch");
    }
    out.assign((size_t) C * hp.latent_h * hp.latent_w * T, 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t tok = 0; tok < p; ++tok) {
            const int64_t py = tok / gw;
            const int64_t px = tok % gw;
            for (int64_t j = 0; j < C * ps * ps; ++j) {
                const int64_t c  = j % C;
                const int64_t pw = (j / C) % ps;
                const int64_t ph = (j / (C * ps)) % ps;
                out[(size_t) (c + C * ((py * ps + ph) + hp.latent_h * ((px * ps + pw) + hp.latent_w * t)))] =
                    v[(size_t) (j + C * ps * ps * (tok + p * t))];
            }
        }
    }
}
