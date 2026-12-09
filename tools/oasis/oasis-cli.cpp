#include "oasis.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// Parity driver: compares one DiT forward against the PyTorch reference dumps made by
// oasis-htp/tools/dit_ref.py. Reference files are raw float32, shapes by convention.

namespace {

enum ref_layout {
    REF_TOKENS,  // [T, gh, gw, D]
    REF_FRAMES,  // [T, D]
    REF_IMAGE,   // [T, C, H, W]
};

struct capture_desc {
    std::string name;
    ref_layout  layout;
    int64_t     width;
};

struct cmp_result {
    double max_abs  = 0.0;
    double ref_max  = 0.0;
    double cos      = 0.0;
    double rms      = 0.0;
    double rel() const { return ref_max > 0.0 ? max_abs / ref_max : max_abs; }
};

std::vector<float> read_bin(const std::string & path) {
    std::ifstream fin(path, std::ios::binary | std::ios::ate);
    if (!fin) {
        throw std::runtime_error("oasis: cannot open " + path);
    }
    const std::streamsize bytes = fin.tellg();
    if (bytes % (std::streamsize) sizeof(float) != 0) {
        throw std::runtime_error("oasis: bad size for " + path);
    }
    std::vector<float> out((size_t) (bytes / (std::streamsize) sizeof(float)));
    fin.seekg(0, std::ios::beg);
    fin.read(reinterpret_cast<char *>(out.data()), bytes);
    if (!fin) {
        throw std::runtime_error("oasis: short read for " + path);
    }
    return out;
}

bool file_exists(const std::string & path) {
    std::ifstream fin(path, std::ios::binary);
    return (bool) fin;
}

cmp_result compare_tokens(const std::vector<float> & ref, const std::vector<float> & our,
        int64_t T, int64_t gh, int64_t gw, int64_t width) {
    cmp_result r;
    double dot = 0.0, nn_ref = 0.0, nn_our = 0.0, sq = 0.0;
    const int64_t p = gh * gw;
    if ((int64_t) ref.size() != T * p * width || (int64_t) our.size() != T * p * width) {
        throw std::runtime_error("oasis: token tensor size mismatch");
    }
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t pp = 0; pp < p; ++pp) {
            for (int64_t d = 0; d < width; ++d) {
                const double a = ref[(size_t) (((t * p) + pp) * width + d)];
                const double b = our[(size_t) (d + width * (pp + p * t))];
                const double diff = std::fabs(a - b);
                r.max_abs = std::max(r.max_abs, diff);
                r.ref_max = std::max(r.ref_max, std::fabs(a));
                dot += a * b;
                nn_ref += a * a;
                nn_our += b * b;
                sq += diff * diff;
            }
        }
    }
    r.cos = dot / (std::sqrt(nn_ref) * std::sqrt(nn_our) + 1e-30);
    r.rms = std::sqrt(sq / (double) ref.size());
    return r;
}

cmp_result compare_frames(const std::vector<float> & ref, const std::vector<float> & our,
        int64_t T, int64_t width) {
    cmp_result r;
    double dot = 0.0, nn_ref = 0.0, nn_our = 0.0, sq = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t d = 0; d < width; ++d) {
            const double a = ref[(size_t) (t * width + d)];
            const double b = our[(size_t) (d + width * t)];
            const double diff = std::fabs(a - b);
            r.max_abs = std::max(r.max_abs, diff);
            r.ref_max = std::max(r.ref_max, std::fabs(a));
            dot += a * b;
            nn_ref += a * a;
            nn_our += b * b;
            sq += diff * diff;
        }
    }
    r.cos = dot / (std::sqrt(nn_ref) * std::sqrt(nn_our) + 1e-30);
    r.rms = std::sqrt(sq / (double) ref.size());
    return r;
}

cmp_result compare_flat(const std::vector<float> & ref, const std::vector<float> & our) {
    cmp_result r;
    if (ref.size() != our.size() || ref.empty()) {
        throw std::runtime_error("oasis: flat tensor size mismatch");
    }
    double dot = 0.0, nn_ref = 0.0, nn_our = 0.0, sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i];
        const double b = our[i];
        const double diff = std::fabs(a - b);
        r.max_abs = std::max(r.max_abs, diff);
        r.ref_max = std::max(r.ref_max, std::fabs(a));
        dot += a * b;
        nn_ref += a * a;
        nn_our += b * b;
        sq += diff * diff;
    }
    r.cos = dot / (std::sqrt(nn_ref) * std::sqrt(nn_our) + 1e-30);
    r.rms = std::sqrt(sq / (double) ref.size());
    return r;
}

cmp_result compare_image(const std::vector<float> & ref, const std::vector<float> & our,
        int64_t T, int64_t C, int64_t H, int64_t W) {
    cmp_result r;
    double dot = 0.0, nn_ref = 0.0, nn_our = 0.0, sq = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    const double a = ref[(size_t) (((t * C + c) * H + h) * W + w)];
                    const double b = our[(size_t) (c + C * (h + H * (w + W * t)))];
                    const double diff = std::fabs(a - b);
                    r.max_abs = std::max(r.max_abs, diff);
                    r.ref_max = std::max(r.ref_max, std::fabs(a));
                    dot += a * b;
                    nn_ref += a * a;
                    nn_our += b * b;
                    sq += diff * diff;
                }
            }
        }
    }
    r.cos = dot / (std::sqrt(nn_ref) * std::sqrt(nn_our) + 1e-30);
    r.rms = std::sqrt(sq / (double) ref.size());
    return r;
}

void write_bin(const std::string & path, const std::vector<float> & data) {
    FILE * f = fopen(path.c_str(), "wb");
    if (f == nullptr) {
        throw std::runtime_error("oasis: cannot write " + path);
    }
    fwrite(data.data(), sizeof(float), data.size(), f);
    fclose(f);
}

// patch layout [out_dim, tokens, T] -> (C, H, W, T) with the reference patch order
std::vector<float> unpatchify(const std::vector<float> & v, const oasis_hparams & hp, int64_t T) {
    const int64_t C  = hp.n_in_ch;
    const int64_t ps = hp.patch_size;
    const int64_t gh = hp.latent_h / ps;
    const int64_t gw = hp.latent_w / ps;
    const int64_t p  = gh * gw;
    std::vector<float> out((size_t) C * hp.latent_h * hp.latent_w * T, 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t tok = 0; tok < p; ++tok) {
            const int64_t py = tok / gw;
            const int64_t px = tok % gw;
            for (int64_t j = 0; j < C * ps * ps; ++j) {
                const int64_t c  = j % C;
                const int64_t pw = (j / C) % ps;
                const int64_t ph = (j / (C * ps)) % ps;
                const int64_t y  = py * ps + ph;
                const int64_t x  = px * ps + pw;
                out[(size_t) (c + C * (y + hp.latent_h * (x + hp.latent_w * t)))] =
                    v[(size_t) (j + C * ps * ps * (tok + p * t))];
            }
        }
    }
    return out;
}

struct options {
    std::string model;
    std::string parity_dir;
    std::string dump_dir;
    std::string dump_weight;
    std::string cases   = "T2,T4,T8";
    bool        rollout = false;
    int32_t     frames  = 3;
    int32_t     steps   = 4;
    int32_t     seed    = 1234;
    double      rel     = 1e-4;
    double      cos_min = 0.999999;
};

std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == sep) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        out.push_back(cur);
    }
    return out;
}

int run_parity(const options & opt) {
    oasis_model * m = oasis_model_load(opt.model.c_str());
    if (!opt.dump_weight.empty()) {
        const ggml_tensor * tw = nullptr;
        auto itw = m->w.find(opt.dump_weight);
        if (itw != m->w.end()) {
            tw = itw->second;
        } else {
            auto itc = m->c.find(opt.dump_weight);
            if (itc != m->c.end()) {
                tw = itc->second;
            }
        }
        if (tw == nullptr) {
            throw std::runtime_error("oasis: no tensor " + opt.dump_weight);
        }
        std::vector<float> d;
        oasis_tensor_get(tw, d);
        if (!opt.dump_dir.empty()) {
            write_bin(opt.dump_dir + "/w.bin", d);
        }
        printf("weight %s ne=[%lld,%lld,%lld,%lld] elems %zu first %g\n",
                opt.dump_weight.c_str(),
                (long long) tw->ne[0], (long long) tw->ne[1],
                (long long) tw->ne[2], (long long) tw->ne[3], d.size(), (double) d[0]);
    }
    const oasis_hparams & hp = m->hp;
    const int64_t gh = hp.latent_h / hp.patch_size;
    const int64_t gw = hp.latent_w / hp.patch_size;

    std::vector<capture_desc> caps;
    caps.push_back({ "x_embedder",    REF_TOKENS, (int64_t) hp.n_embd });
    caps.push_back({ "t_embedder",    REF_FRAMES, (int64_t) hp.n_embd });
    caps.push_back({ "external_cond", REF_FRAMES, (int64_t) hp.n_embd });
    caps.push_back({ "blocks.00",     REF_TOKENS, (int64_t) hp.n_embd });
    caps.push_back({ "blocks.00.s_attn", REF_TOKENS, (int64_t) hp.n_embd });
    caps.push_back({ "blocks.00.s_mlp",  REF_TOKENS, (int64_t) hp.n_embd });
    caps.push_back({ "blocks.00.t_attn", REF_TOKENS, (int64_t) hp.n_embd });
    caps.push_back({ "blocks.00.t_mlp",  REF_TOKENS, (int64_t) hp.n_embd });
    for (uint32_t i = 1; i < hp.n_block; ++i) {
        char name[32];
        snprintf(name, sizeof(name), "blocks.%02d", i);
        caps.push_back({ name, REF_TOKENS, (int64_t) hp.n_embd });
    }
    caps.push_back({ "final_layer", REF_TOKENS, (int64_t) hp.out_dim() });

    int n_fail = 0;
    for (const auto & case_name : split(opt.cases, ',')) {
        const std::string dir = opt.parity_dir + "/" + case_name;
        const int64_t T = std::stoll(case_name.substr(1));
        if (T > OASIS_MAX_FRAMES) {
            throw std::runtime_error("oasis: case window too large");
        }
        printf("\n=== %s (T=%lld) ===\n", case_name.c_str(), (long long) T);

        std::vector<float> in_x = read_bin(dir + "/in/x.bin");
        std::vector<float> in_t = read_bin(dir + "/in/t.bin");
        std::vector<float> in_a = read_bin(dir + "/in/actions.bin");
        if ((int64_t) in_t.size() != T) {
            throw std::runtime_error("oasis: t size mismatch");
        }
        // the reference stores the window as (T, C, H, W), the graph input is (C, H, W, T)
        {
            const int64_t C = hp.n_in_ch, H = hp.latent_h, W = hp.latent_w;
            std::vector<float> win(in_x.size());
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t c = 0; c < C; ++c) {
                    for (int64_t h = 0; h < H; ++h) {
                        for (int64_t w = 0; w < W; ++w) {
                            win[c + C * (h + H * (w + W * t))] = in_x[(size_t) (((t * C + c) * H + h) * W + w)];
                        }
                    }
                }
            }
            in_x = win;
        }

        std::vector<float> tfreq;
        oasis_timestep_freq(hp, in_t.data(), (int32_t) T, tfreq);

        oasis_dit_window * w = oasis_dit_window_new(m, (int32_t) T, true);
        oasis_dit_set_inputs(m, w, in_x, tfreq, in_a);
        oasis_dit_forward(m, w);

        if (!opt.dump_dir.empty()) {
            for (const auto & kv : w->capture) {
                if (kv.second->data == nullptr) {
                    continue;
                }
                std::vector<float> dv;
                oasis_tensor_get(kv.second, dv);
                write_bin(opt.dump_dir + "/" + case_name + "_" + kv.first + ".bin", dv);
            }
            std::vector<float> dv;
            oasis_tensor_get(w->out_v, dv);
            write_bin(opt.dump_dir + "/" + case_name + "_v.bin", dv);
        }

        const double rel_gate = opt.rel;
        const double cos_gate = opt.cos_min;
        printf("%-22s %10s %10s %10s %9s\n", "tensor", "max_abs", "rel", "rms", "cos");

        for (const auto & cap : caps) {
            const std::string path = dir + "/inter/" + cap.name + ".bin";
            auto it = w->capture.find(cap.name);
            if (!file_exists(path)) {
                continue;
            }
            if (it == w->capture.end()) {
                printf("%-22s MISSING in graph\n", cap.name.c_str());
                ++n_fail;
                continue;
            }
            std::vector<float> our;
            oasis_tensor_get(it->second, our);
            const std::vector<float> ref = read_bin(path);
            cmp_result r;
            if (cap.layout == REF_TOKENS) {
                r = compare_tokens(ref, our, T, gh, gw, cap.width);
            } else {
                r = compare_frames(ref, our, T, cap.width);
            }
            const bool pass = r.rel() <= rel_gate && r.cos >= cos_gate;
            printf("%-22s %10.3e %10.3e %10.3e %12.8f %s\n",
                    cap.name.c_str(), r.max_abs, r.rel(), r.rms, r.cos, pass ? "ok" : "FAIL");
            if (!pass) {
                ++n_fail;
            }
        }

        {
            std::vector<float> v;
            oasis_tensor_get(w->out_v, v);
            const std::vector<float> ours_img = unpatchify(v, hp, T);
            const std::vector<float> ref_img = read_bin(dir + "/out.bin");
            const cmp_result r = compare_image(ref_img, ours_img, T, hp.n_in_ch, hp.latent_h, hp.latent_w);
            const bool pass = r.rel() <= rel_gate && r.cos >= cos_gate;
            printf("%-22s %10.3e %10.3e %10.3e %12.8f %s\n",
                    "v (unpatchified)", r.max_abs, r.rel(), r.rms, r.cos, pass ? "ok" : "FAIL");
            if (!pass) {
                ++n_fail;
            }
        }

        oasis_dit_window_free(w);
    }

    oasis_model_free(m);
    printf("\n%s: %d failing tensors\n", n_fail == 0 ? "PASS" : "FAIL", n_fail);
    return n_fail == 0 ? 0 : 1;
}

// Sigmoid beta schedule of the reference utils.py, then cumprod(1 - beta).
void schedule_alphas_cumprod(int64_t n, std::vector<float> & ac) {
    const double start = -3.0, end = 3.0;
    auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    const float v_start = (float) sigmoid(start);
    const float v_end   = (float) sigmoid(end);
    std::vector<float> alpha((size_t) n + 1);
    for (int64_t i = 0; i <= n; ++i) {
        const float t = (float) i / (float) n;
        alpha[(size_t) i] = (-(float) sigmoid((double) (t * (end - start) + start)) + v_end) / (v_end - v_start);
    }
    const float a0 = alpha[0];
    for (int64_t i = 0; i <= n; ++i) {
        alpha[(size_t) i] /= a0;
    }
    ac.resize((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        float beta = 1.0f - alpha[(size_t) i + 1] / alpha[(size_t) i];
        beta = std::min(std::max(beta, 0.0f), 0.999f);
        ac[(size_t) i] = i == 0 ? 1.0f - beta : ac[(size_t) i - 1] * (1.0f - beta);
    }
}

// splitmix64 -> Box-Muller stream, same values as the reference harness.
void noise_stream(uint64_t seed, size_t n, std::vector<float> & out) {
    out.assign(n, 0.0f);
    if (n == 0) {
        return;
    }
    const uint64_t m1 = 0x9E3779B97F4A7C15ull;
    const uint64_t m2 = 0xBF58476D1CE4E5B9ull;
    const uint64_t m3 = 0x94D049BB133111EBull;
    auto mix = [=](uint64_t z) {
        z = (z ^ (z >> 30)) * m2;
        z = (z ^ (z >> 27)) * m3;
        return z ^ (z >> 31);
    };
    const double pi = 3.14159265358979323846;
    const size_t pairs = (n + 1) / 2;
    for (size_t k = 0; k < pairs; ++k) {
        const uint64_t za = mix(seed + m1 * (2 * k + 1));
        const uint64_t zb = mix(seed + m1 * (2 * k + 2));
        const double u1 = std::max((double) (za >> 11) * (1.0 / 9007199254740992.0), 1.1102230246251565e-16);
        const double u2 = (double) (zb >> 11) * (1.0 / 9007199254740992.0);
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double th = 2.0 * pi * u2;
        out[2 * k] = (float) (r * std::cos(th));
        if (2 * k + 1 < n) {
            out[2 * k + 1] = (float) (r * std::sin(th));
        }
    }
}

// Full rollout over the fixed action sequence, compared against the reference dumps.
int run_rollout(const options & opt) {
    oasis_model * m = oasis_model_load(opt.model.c_str());
    const oasis_hparams & hp = m->hp;
    const int64_t C = hp.n_in_ch, H = hp.latent_h, W = hp.latent_w;
    const int64_t E = C * H * W;
    const int64_t frames = opt.frames;
    const int64_t steps  = opt.steps;
    const std::string & dir = opt.parity_dir;

    std::vector<float> ac;
    schedule_alphas_cumprod(1000, ac);
    std::vector<float> actions = read_bin(dir + "/actions.bin");
    if ((int64_t) actions.size() < frames * hp.n_ext_cond) {
        throw std::runtime_error("oasis: actions size mismatch");
    }

    std::vector<std::vector<float>> x((size_t) frames);
    x[0] = read_bin(dir + "/latent_f00.bin");
    if ((int64_t) x[0].size() != E) {
        throw std::runtime_error("oasis: latent_f00 size mismatch");
    }

    const double rel_gate = opt.rel;
    const double cos_gate = opt.cos_min;
    int n_fail = 0;
    printf("%-18s %10s %10s %10s %12s %s\n", "step", "max_abs", "rel", "rms", "cos", "");

    std::vector<float> xc_g;

    for (int64_t i = 1; i < frames; ++i) {
        std::vector<float> chunk;
        noise_stream((uint64_t) opt.seed + 1000u * (uint64_t) (i + 1), (size_t) E, chunk);
        for (float & c : chunk) {
            c = std::min(std::max(c, -20.0f), 20.0f);
        }
        x[(size_t) i] = chunk;

        const int64_t start = std::max<int64_t>(0, i + 1 - OASIS_MAX_FRAMES);
        const int64_t T = i + 1 - start;
        const int64_t n_ctx = T - 1;
        oasis_dit_window * w = oasis_dit_window_new(m, (int32_t) T, false);

        for (int64_t step = 0; step < steps; ++step) {
            const int64_t noise_idx = 100 - step;
            const int64_t ctx_idx = std::min<int64_t>(noise_idx, 30);
            const float t_ctx_val = 10.0f * (float) ctx_idx - 1.0f;
            const float t_val = 10.0f * (float) noise_idx - 1.0f;
            float t_next_val = 10.0f * (float) (noise_idx - 1) - 1.0f;
            if (t_next_val < 0.0f) {
                t_next_val = t_val;
            }

            std::vector<float> xc((size_t) E * T);
            for (int64_t k = 0; k < T; ++k) {
                std::memcpy(&xc[(size_t) E * k], x[(size_t) (start + k)].data(), (size_t) E * sizeof(float));
            }
            std::vector<float> tvals((size_t) T, t_ctx_val);
            tvals[(size_t) T - 1] = t_val;

            if (n_ctx > 0) {
                std::vector<float> cn;
                noise_stream((uint64_t) opt.seed + 2000u * (uint64_t) (i + 1) + (uint64_t) step, (size_t) E * n_ctx, cn);
                for (float & c : cn) {
                    c = std::min(std::max(c, -20.0f), 20.0f);
                }
                const float a = ac[(size_t) std::min<int64_t>(std::max<int64_t>((int64_t) t_ctx_val, 0), 999)];
                const float sa = std::sqrt(a);
                const float sn = std::sqrt(1.0f - a);
                for (size_t e = 0; e < (size_t) E * n_ctx; ++e) {
                    xc[e] = sa * xc[e] + sn * cn[e];
                }
            }

            // host latents are (C, H, W) numpy order, the graph tensor is channel strided
            xc_g.assign((size_t) E * T, 0.0f);
            for (int64_t k = 0; k < T; ++k) {
                for (int64_t c = 0; c < C; ++c) {
                    for (int64_t h = 0; h < H; ++h) {
                        for (int64_t wq = 0; wq < W; ++wq) {
                            xc_g[(size_t) (E * k + c + C * (h + H * wq))] =
                                xc[(size_t) (E * k + (c * H + h) * W + wq)];
                        }
                    }
                }
            }

            std::vector<float> tfreq;
            oasis_timestep_freq(hp, tvals.data(), (int32_t) T, tfreq);
            std::vector<float> act((size_t) hp.n_ext_cond * T);
            for (int64_t k = 0; k < T; ++k) {
                std::memcpy(&act[(size_t) hp.n_ext_cond * k],
                        &actions[(size_t) hp.n_ext_cond * (start + k)], (size_t) hp.n_ext_cond * sizeof(float));
            }

            oasis_dit_set_inputs(m, w, xc_g, tfreq, act);
            oasis_dit_forward(m, w);

            std::vector<float> raw;
            oasis_tensor_get(w->out_v, raw);
            std::vector<float> vg;
            oasis_dit_unpatchify(hp, raw, (int32_t) T, vg);

            std::vector<float> v((size_t) E * T);
            for (int64_t k = 0; k < T; ++k) {
                for (int64_t c = 0; c < C; ++c) {
                    for (int64_t h = 0; h < H; ++h) {
                        for (int64_t wq = 0; wq < W; ++wq) {
                            v[(size_t) (E * k + (c * H + h) * W + wq)] =
                                vg[(size_t) (E * k + c + C * (h + H * wq))];
                        }
                    }
                }
            }

            char fn[64];
            snprintf(fn, sizeof(fn), "v_f%02d_s%03d.bin", (int) i, (int) step);
            const cmp_result rv = compare_flat(read_bin(dir + "/" + fn), v);
            const bool ok_v = rv.rel() <= rel_gate && rv.cos >= cos_gate;
            printf("v f%02d s%03d        %10.3e %10.3e %10.3e %12.8f %s\n",
                    (int) i, (int) step, rv.max_abs, rv.rel(), rv.rms, rv.cos, ok_v ? "ok" : "FAIL");
            if (!ok_v) {
                ++n_fail;
            }

            const float a_n = ac[(size_t) std::min<int64_t>(std::max<int64_t>((int64_t) t_next_val, 0), 999)];
            const float san = std::sqrt(a_n);
            const float snn = std::sqrt(1.0f - a_n);
            std::vector<float> x_pred((size_t) E * T);
            for (int64_t k = 0; k < T; ++k) {
                const float at = ac[(size_t) std::min<int64_t>(std::max<int64_t>((int64_t) tvals[(size_t) k], 0), 999)];
                const float sat = std::sqrt(at);
                const float snt = std::sqrt(1.0f - at);
                const float inv = std::sqrt(1.0f / at - 1.0f);
                for (int64_t e = 0; e < E; ++e) {
                    const size_t idx = (size_t) (E * k + e);
                    const float x_start = sat * xc[idx] - snt * v[idx];
                    const float x_noise = (xc[idx] / sat - x_start) / inv;
                    x_pred[idx] = san * x_start + snn * x_noise;
                }
            }
            snprintf(fn, sizeof(fn), "x_f%02d_s%03d.bin", (int) i, (int) step);
            const cmp_result rx = compare_flat(read_bin(dir + "/" + fn), x_pred);
            const bool ok_x = rx.rel() <= rel_gate && rx.cos >= cos_gate;
            printf("x f%02d s%03d        %10.3e %10.3e %10.3e %12.8f %s\n",
                    (int) i, (int) step, rx.max_abs, rx.rel(), rx.rms, rx.cos, ok_x ? "ok" : "FAIL");
            if (!ok_x) {
                ++n_fail;
            }

            std::memcpy(x[(size_t) i].data(), &x_pred[(size_t) E * (T - 1)], (size_t) E * sizeof(float));
        }
        oasis_dit_window_free(w);
    }

    oasis_model_free(m);
    printf("\n%s: %d failing steps\n", n_fail == 0 ? "PASS" : "FAIL", n_fail);
    return n_fail == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("oasis: missing value for " + arg);
            }
            return argv[++i];
        };
        if (arg == "--model") {
            opt.model = next();
        } else if (arg == "--dit-parity") {
            opt.parity_dir = next();
        } else if (arg == "--dump-weight") {
            opt.dump_weight = next();
        } else if (arg == "--dump") {
            opt.dump_dir = next();
        } else if (arg == "--rollout") {
            opt.rollout = true;
        } else if (arg == "--frames") {
            opt.frames = std::stoi(next());
        } else if (arg == "--steps") {
            opt.steps = std::stoi(next());
        } else if (arg == "--seed") {
            opt.seed = std::stoi(next());
        } else if (arg == "--cases") {
            opt.cases = next();
        } else if (arg == "--rel") {
            opt.rel = std::stod(next());
        } else if (arg == "--cos") {
            opt.cos_min = std::stod(next());
        } else if (arg == "--help" || arg == "-h") {
            printf("usage: llama-oasis --model <gguf> --dit-parity <dir> [--cases T2,T4,T8]\n"
                   "                   [--rel R] [--cos C]\n");
            return 0;
        } else {
            fprintf(stderr, "oasis: unknown argument %s\n", arg.c_str());
            return 2;
        }
    }
    if (opt.model.empty() || opt.parity_dir.empty()) {
        fprintf(stderr, "oasis: --model and --dit-parity are required\n");
        return 2;
    }
    try {
        if (opt.rollout) {
            return run_rollout(opt);
        }
        return run_parity(opt);
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
