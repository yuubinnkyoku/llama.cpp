#include "oasis.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#ifndef _WIN32
#include <sys/resource.h>
#endif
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

    std::string vae_model;
    std::string vae_parity;
    std::string vae_encode_in;
    std::string vae_decode_in;
    std::string vae_out;
    std::string frame_dir;
    std::string frame_ref;
    bool        progress = false;
    bool        frame_stream = false;
    bool        layout_selftest = false;
    bool        smoke = false;
    bool        load_only = false;
    bool        op_profile = false;
    bool        htp_sweep  = false;
    bool        htp_sweep_quant = false;
};

static void set_env(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val);
#else
    setenv(key, val, 1);
#endif
}

// FNV-1a over the float bits. The derived constants come from libm trig, so the hash is a
// run to run check on one machine. Cross machine agreement is checked on the dumped values.
uint64_t hash_floats(const std::vector<float> & v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) {
        uint32_t b = 0;
        std::memcpy(&b, &f, sizeof(b));
        for (int i = 0; i < 4; ++i) {
            h ^= (uint64_t) ((b >> (8 * i)) & 0xffu);
            h *= 1099511628211ull;
        }
    }
    return h;
}

// CPU time of the process. Wall time on a shared phone follows the background load, so the
// CPU number is the one to compare across runs. Returns -1 where it is not available.
double cpu_ms() {
#ifndef _WIN32
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return -1.0;
    }
    return (double) ru.ru_utime.tv_sec * 1000.0 + (double) ru.ru_utime.tv_usec / 1000.0
         + (double) ru.ru_stime.tv_sec * 1000.0 + (double) ru.ru_stime.tv_usec / 1000.0;
#else
    return -1.0;
#endif
}

// One line of the process memory, for the swap guard and the RSS record.
void print_proc_mem(const char * tag) {
    std::ifstream fin("/proc/self/status");
    std::string line;
    long rss = -1, swap = -1;
    while (std::getline(fin, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            rss = std::atol(line.c_str() + 6);
        } else if (line.rfind("VmSwap:", 0) == 0) {
            swap = std::atol(line.c_str() + 7);
        }
    }
    printf("mem %-10s VmRSS %ld kB VmSwap %ld kB\n", tag, rss, swap);
}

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

void decode_frames(oasis_vae * v, const std::vector<std::vector<float>> & lat, const options & opt);
void decode_one(oasis_vae * v, oasis_vae_graph * g, const std::vector<float> & lat, const options & opt, int64_t f);
void decode_table_header();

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
    printf("threads %d, frames %lld, steps %lld\n", oasis_threads(), (long long) frames, (long long) steps);
    std::vector<float> actions;
    std::vector<std::vector<float>> x((size_t) frames);
    if (opt.smoke) {
        // no reference data: one hot actions that cycle, and a noise prompt latent
        actions.assign((size_t) frames * hp.n_ext_cond, 0.0f);
        for (int64_t k = 0; k < frames; ++k) {
            actions[(size_t) (k * hp.n_ext_cond + (k * 7) % hp.n_ext_cond)] = 1.0f;
        }
        noise_stream((uint64_t) opt.seed + 999u, (size_t) E, x[0]);
        for (float & c : x[0]) {
            c = std::min(std::max(c, -20.0f), 20.0f);
        }
    } else {
        actions = read_bin(dir + "/actions.bin");
        if ((int64_t) actions.size() < frames * hp.n_ext_cond) {
            throw std::runtime_error("oasis: actions size mismatch");
        }
        x[0] = read_bin(dir + "/latent_f00.bin");
        if ((int64_t) x[0].size() != E) {
            throw std::runtime_error("oasis: latent_f00 size mismatch");
        }
    }

    const double rel_gate = opt.rel;
    const double cos_gate = opt.cos_min;
    int n_fail = 0;
    printf("%-18s %10s %10s %10s %12s %s\n", "step", "max_abs", "rel", "rms", "cos", "");

    std::vector<float> xc_g;

    // --frame-stream decodes a frame as soon as its window ends, so a wrapper can show the run
    // while it goes. The images are the same as the batch decode at the end of the rollout.
    oasis_vae *       v_stream = nullptr;
    oasis_vae_graph * g_stream = nullptr;
    if (opt.frame_stream) {
        if (opt.vae_model.empty() || opt.frame_dir.empty()) {
            throw std::runtime_error("oasis: --frame-stream needs --vae and --frame-dir");
        }
        std::filesystem::create_directories(opt.frame_dir);
        v_stream = oasis_vae_load(opt.vae_model.c_str());
        g_stream = oasis_vae_decode_new(v_stream, false);
        decode_table_header();
        decode_one(v_stream, g_stream, x[0], opt, 0);
    }

    for (int64_t i = 1; i < frames; ++i) {
        const auto t_frame0 = std::chrono::steady_clock::now();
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

        char probe[64];
        snprintf(probe, sizeof(probe), "v_f%02d_s%03d.bin", (int) i, 0);
        const bool cmp_steps = !opt.smoke && file_exists(dir + "/" + probe);
        if (!opt.smoke && !cmp_steps) {
            printf("frame f%02d: no per step reference, steps are not compared\n", (int) i);
        }

        double dit_ms = 0.0;
        const double cpu_win = cpu_ms();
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
            const double c0 = cpu_ms();
            const auto t0 = std::chrono::steady_clock::now();
            oasis_dit_forward(m, w);
            const auto t1 = std::chrono::steady_clock::now();
            const double fwd_cpu = cpu_ms() - c0;
            const double fwd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            dit_ms += fwd_ms;
            if (opt.smoke) {
                printf("forward T=%02d %8.1f ms wall %8.1f ms cpu\n", (int) T, fwd_ms, fwd_cpu);
            } else if (opt.progress) {
                // stdout is a file or a pipe under a wrapper, so flush instead of relying on the
                // line buffer, which only a terminal gives us
                printf("progress f%02d/%02d s%03d/%03d %8.1f ms\n",
                        (int) i, (int) (frames - 1), (int) step + 1, (int) steps, fwd_ms);
                fflush(stdout);
            }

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
            if (opt.smoke) {
                double vmax = 0.0;
                for (float e : v) {
                    if (!std::isfinite(e)) {
                        ++n_fail;
                    }
                    vmax = std::max(vmax, (double) std::fabs(e));
                }
                printf("v f%02d s%03d        max %.6f\n", (int) i, (int) step, vmax);
            } else if (cmp_steps) {
                snprintf(fn, sizeof(fn), "v_f%02d_s%03d.bin", (int) i, (int) step);
                const cmp_result rv = compare_flat(read_bin(dir + "/" + fn), v);
                const bool ok_v = rv.rel() <= rel_gate && rv.cos >= cos_gate;
                printf("v f%02d s%03d        %10.3e %10.3e %10.3e %12.8f %s\n",
                        (int) i, (int) step, rv.max_abs, rv.rel(), rv.rms, rv.cos, ok_v ? "ok" : "FAIL");
                if (!ok_v) {
                    ++n_fail;
                }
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
            if (opt.smoke) {
                double xmax = 0.0;
                for (float e : x_pred) {
                    if (!std::isfinite(e)) {
                        ++n_fail;
                    }
                    xmax = std::max(xmax, (double) std::fabs(e));
                }
                printf("x f%02d s%03d        max %.6f\n", (int) i, (int) step, xmax);
            } else if (cmp_steps) {
                snprintf(fn, sizeof(fn), "x_f%02d_s%03d.bin", (int) i, (int) step);
                const cmp_result rx = compare_flat(read_bin(dir + "/" + fn), x_pred);
                const bool ok_x = rx.rel() <= rel_gate && rx.cos >= cos_gate;
                printf("x f%02d s%03d        %10.3e %10.3e %10.3e %12.8f %s\n",
                        (int) i, (int) step, rx.max_abs, rx.rel(), rx.rms, rx.cos, ok_x ? "ok" : "FAIL");
                if (!ok_x) {
                    ++n_fail;
                }
            }

            std::memcpy(x[(size_t) i].data(), &x_pred[(size_t) E * (T - 1)], (size_t) E * sizeof(float));
        }
        oasis_dit_window_free(w);
        const double frame_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_frame0).count();
        printf("frame f%02d wall %9.1f ms host %8.1f ms\n", (int) i, frame_ms, frame_ms - dit_ms);
        printf("window f%02d T=%02d %2lld forwards %9.1f ms total %8.1f ms/forward %8.1f ms cpu/forward\n",
                (int) i, (int) T, (long long) steps, dit_ms, dit_ms / (double) steps,
                (cpu_ms() - cpu_win) / (double) steps);
        if (g_stream) {
            decode_one(v_stream, g_stream, x[(size_t) i], opt, i);
            printf("image f%02d written\n", (int) i);
            fflush(stdout);
        }
    }

    if (!opt.frame_dir.empty() && !opt.frame_stream) {
        if (opt.vae_model.empty()) {
            throw std::runtime_error("oasis: --frame-dir needs --vae");
        }
        oasis_vae * v = oasis_vae_load(opt.vae_model.c_str());
        decode_frames(v, x, opt);
        oasis_vae_free(v);
    }
    if (g_stream) {
        oasis_vae_graph_free(g_stream);
    }
    if (v_stream) {
        oasis_vae_free(v_stream);
    }

    oasis_model_free(m);
    printf("\n%s: %d failing steps\n", n_fail == 0 ? "PASS" : "FAIL", n_fail);
    return n_fail == 0 ? 0 : 1;
}


// The reference stores token major tensors as (1, tokens, channels), which is the same
// flat order as the graph (channels, tokens), so those compare element by element.
int run_vae_parity(const options & opt) {
    oasis_vae * v = oasis_vae_load(opt.vae_model.c_str());
    const oasis_vae_hparams & hp = v->hp;

    std::string err;
    if (!oasis_vae_layout_selftest(hp, err)) {
        printf("layout selftest FAIL: %s\n", err.c_str());
        oasis_vae_free(v);
        return 1;
    }
    printf("layout selftest ok\n");

    int n_fail = 0;
    if (file_exists(opt.vae_parity + "/rotary.bin")) {
        double max_abs = 0.0;
        int64_t n_bad = 0;
        oasis_vae_check_rope(v, read_bin(opt.vae_parity + "/rotary.bin"), max_abs, n_bad);
        printf("rotary table vs reference: max_abs %.3e, %lld bad pairs\n",
                max_abs, (long long) n_bad);
        if (n_bad != 0) {
            ++n_fail;
        }
    }
    auto compare_set = [&](oasis_vae_graph * g, const std::string & dir) {
        printf("%-22s %10s %10s %10s %12s\n", "tensor", "max_abs", "rel", "rms", "cos");
        for (const auto & kv : g->capture) {
            const std::string path = dir + "/" + kv.first + ".bin";
            if (!file_exists(path)) {
                continue;
            }
            std::vector<float> ref = read_bin(path);
            std::vector<float> our;
            oasis_tensor_get(kv.second, our);
            const cmp_result r = compare_flat(ref, our);
            const bool ok = r.rel() <= opt.rel && r.cos >= opt.cos_min;
            printf("%-22s %10.3e %10.3e %10.3e %12.8f %s\n",
                    kv.first.c_str(), r.max_abs, r.rel(), r.rms, r.cos, ok ? "ok" : "FAIL");
            if (!ok) {
                ++n_fail;
            }
        }
    };

    const std::string enc_dir = opt.vae_parity + "/encode";
    if (file_exists(enc_dir + "/in/x.bin")) {
        std::vector<float> img = read_bin(enc_dir + "/in/x.bin");
        std::vector<float> gimg;
        oasis_vae_image_to_graph(hp, img, gimg);
        oasis_vae_graph * g = oasis_vae_encode_new(v, true);
        ggml_backend_tensor_set(g->in, gimg.data(), 0, gimg.size() * sizeof(float));
        oasis_vae_forward(v, g);
        printf("\n=== vae encode (image to mean) ===\n");
        compare_set(g, enc_dir);
        oasis_vae_graph_free(g);
    }

    const std::string dec_dir = opt.vae_parity + "/decode";
    if (file_exists(dec_dir + "/in/z.bin")) {
        std::vector<float> z = read_bin(dec_dir + "/in/z.bin");
        if (z.size() != (size_t) hp.latent_dim * hp.n_tokens()) {
            throw std::runtime_error("oasis: vae latent size mismatch");
        }
        oasis_vae_graph * g = oasis_vae_decode_new(v, true);
        ggml_backend_tensor_set(g->in, z.data(), 0, z.size() * sizeof(float));
        oasis_vae_forward(v, g);
        printf("\n=== vae decode (latent to image) ===\n");
        compare_set(g, dec_dir);
        if (file_exists(dec_dir + "/img.bin")) {
            std::vector<float> pred;
            std::vector<float> img;
            oasis_tensor_get(g->out, pred);
            oasis_vae_unpatchify(hp, pred, img);
            const cmp_result r = compare_flat(read_bin(dec_dir + "/img.bin"), img);
            const bool ok = r.rel() <= opt.rel && r.cos >= opt.cos_min;
            printf("%-22s %10.3e %10.3e %10.3e %12.8f %s\n",
                    "img (unpatchified)", r.max_abs, r.rel(), r.rms, r.cos, ok ? "ok" : "FAIL");
            if (!ok) {
                ++n_fail;
            }
        }
        oasis_vae_graph_free(g);
    }

    oasis_vae_free(v);
    printf("\n%s: %d failing tensors\n", n_fail == 0 ? "PASS" : "FAIL", n_fail);
    return n_fail == 0 ? 0 : 1;
}

int run_vae_encode(const options & opt) {
    oasis_vae * v = oasis_vae_load(opt.vae_model.c_str());
    const oasis_vae_hparams & hp = v->hp;
    std::vector<float> img = read_bin(opt.vae_encode_in);
    std::vector<float> gimg;
    oasis_vae_image_to_graph(hp, img, gimg);
    oasis_vae_graph * g = oasis_vae_encode_new(v, false);
    ggml_backend_tensor_set(g->in, gimg.data(), 0, gimg.size() * sizeof(float));
    oasis_vae_forward(v, g);
    std::vector<float> mean;
    oasis_tensor_get(g->out, mean);
    if (!opt.vae_out.empty()) {
        write_bin(opt.vae_out, mean);
    }
    double lo = 1e30, hi = -1e30;
    for (float f : mean) {
        lo = std::min(lo, (double) f);
        hi = std::max(hi, (double) f);
    }
    printf("vae encode: %zu values, min %.6f max %.6f\n", mean.size(), lo, hi);
    oasis_vae_graph_free(g);
    oasis_vae_free(v);
    return 0;
}

int run_vae_decode(const options & opt) {
    oasis_vae * v = oasis_vae_load(opt.vae_model.c_str());
    const oasis_vae_hparams & hp = v->hp;
    std::vector<float> z = read_bin(opt.vae_decode_in);
    if (z.size() != (size_t) hp.latent_dim * hp.n_tokens()) {
        throw std::runtime_error("oasis: vae latent size mismatch");
    }
    oasis_vae_graph * g = oasis_vae_decode_new(v, false);
    ggml_backend_tensor_set(g->in, z.data(), 0, z.size() * sizeof(float));
    oasis_vae_forward(v, g);
    std::vector<float> pred;
    std::vector<float> img;
    oasis_tensor_get(g->out, pred);
    oasis_vae_unpatchify(hp, pred, img);
    if (!opt.vae_out.empty()) {
        write_bin(opt.vae_out, img);
    }
    double lo = 1e30, hi = -1e30;
    for (float f : img) {
        lo = std::min(lo, (double) f);
        hi = std::max(hi, (double) f);
    }
    printf("vae decode: %zu values, min %.6f max %.6f\n", img.size(), lo, hi);
    oasis_vae_graph_free(g);
    oasis_vae_free(v);
    return 0;
}

int run_layout_selftest(const options & opt) {
    oasis_vae * v = oasis_vae_load(opt.vae_model.c_str());
    std::string err;
    const bool ok = oasis_vae_layout_selftest(v->hp, err);
    printf("%s%s\n", ok ? "layout selftest ok" : "layout selftest FAIL: ", ok ? "" : err.c_str());
    oasis_vae_free(v);
    return ok ? 0 : 1;
}

// Load both checkpoints, print what the loader built, and free them. This is the first
// device step: it exercises the file read, the tensor map and the derived constants.
int run_load_only(const options & opt) {
    print_proc_mem("before");
    const auto t0 = std::chrono::steady_clock::now();

    oasis_model * m = oasis_model_load(opt.model.c_str());
    const auto t1 = std::chrono::steady_clock::now();
    oasis_vae * v = oasis_vae_load(opt.vae_model.c_str());
    const auto t2 = std::chrono::steady_clock::now();
    printf("threads %d\n", oasis_threads());

    printf("\n%-6s %8s %14s %14s %14s\n", "part", "tensors", "weights MB", "const MB", "load ms");
    printf("%-6s %8zu %14.1f %14.1f %14.1f\n", "dit", m->w.size(),
            ggml_backend_buffer_get_size(m->buf_w) / 1048576.0,
            ggml_backend_buffer_get_size(m->buf_c) / 1048576.0,
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    printf("%-6s %8zu %14.1f %14.1f %14.1f\n", "vae", v->w.size(),
            ggml_backend_buffer_get_size(v->buf_w) / 1048576.0,
            ggml_backend_buffer_get_size(v->buf_c) / 1048576.0,
            std::chrono::duration<double, std::milli>(t2 - t1).count());

    printf("\n%-22s %10s %20s\n", "derived", "elems", "fnv1a");
    printf("%-22s %10zu %20llx\n", "dit.rope_cos", m->rope_cos_spatial.size(),
            (unsigned long long) hash_floats(m->rope_cos_spatial));
    printf("%-22s %10zu %20llx\n", "dit.rope_sin", m->rope_sin_spatial.size(),
            (unsigned long long) hash_floats(m->rope_sin_spatial));
    printf("%-22s %10zu %20llx\n", "vae.rope_cos", v->rope_cos.size(),
            (unsigned long long) hash_floats(v->rope_cos));
    printf("%-22s %10zu %20llx\n", "vae.rope_sin", v->rope_sin.size(),
            (unsigned long long) hash_floats(v->rope_sin));

    printf("\ndit hp: block %u embd %u ff %u head %u head_dim %u patch %u\n",
            m->hp.n_block, m->hp.n_embd, m->hp.n_ff, m->hp.n_head, m->hp.head_dim, m->hp.patch_size);
    printf("vae hp: enc %u dec %u embd %u patch %u image %ux%u latent %u\n",
            v->hp.n_enc_block, v->hp.n_dec_block, v->hp.n_embd, v->hp.patch_size,
            v->hp.image_h, v->hp.image_w, v->hp.latent_dim);
    // The trig that fills these tables comes from the platform libm, so the device values
    // are compared against the host dump with a tolerance, not against the hash.
    if (!opt.dump_dir.empty()) {
        std::filesystem::create_directories(opt.dump_dir);
        write_bin(opt.dump_dir + "/dit_rope_cos.bin", m->rope_cos_spatial);
        write_bin(opt.dump_dir + "/dit_rope_sin.bin", m->rope_sin_spatial);
        write_bin(opt.dump_dir + "/vae_rope_cos.bin", v->rope_cos);
        write_bin(opt.dump_dir + "/vae_rope_sin.bin", v->rope_sin);
    }
    print_proc_mem("loaded");

    oasis_vae_free(v);
    oasis_model_free(m);
    print_proc_mem("freed");
    return 0;
}

static void decode_table_header() {
    printf("\n%-14s %10s %10s %10s %10s %10s\n", "frame", "min", "max", "psnr", "ms", "cpu ms");
}

// Decode one rollout latent and write the frame image as float32 in (C, H, W) order. The
// reference applies (decode + 1) / 2 and clamps to [0, 1].
void decode_one(oasis_vae * v, oasis_vae_graph * g, const std::vector<float> & lat, const options & opt, int64_t f) {
    const oasis_vae_hparams & hp = v->hp;
    const int64_t L  = hp.latent_dim;
    const int64_t SH = hp.seq_h();
    const int64_t SW = hp.seq_w();

    if ((int64_t) lat.size() != L * SH * SW) {
        throw std::runtime_error("oasis: frame latent size mismatch");
    }
    std::vector<float> z((size_t) L * hp.n_tokens(), 0.0f);
    for (int64_t h = 0; h < SH; ++h) {
        for (int64_t w = 0; w < SW; ++w) {
            for (int64_t c = 0; c < L; ++c) {
                // the rollout holds scaled latents, decode expects them divided back
                z[(size_t) (c + L * (h * SW + w))] = lat[(size_t) ((c * SH + h) * SW + w)] / hp.scaling_factor;
            }
        }
    }
    ggml_backend_tensor_set(g->in, z.data(), 0, z.size() * sizeof(float));
    const double c0 = cpu_ms();
    const auto t0 = std::chrono::steady_clock::now();
    oasis_vae_forward(v, g);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double cms = cpu_ms() - c0;
    std::vector<float> pred;
    std::vector<float> img;
    oasis_tensor_get(g->out, pred);
    oasis_vae_unpatchify(hp, pred, img);
    double lo = 1e30, hi = -1e30;
    for (float & x : img) {
        x = std::min(std::max((x + 1.0f) * 0.5f, 0.0f), 1.0f);
        lo = std::min(lo, (double) x);
        hi = std::max(hi, (double) x);
    }
    char fn[64];
    snprintf(fn, sizeof(fn), "frame_f%02d.bin", (int) f);
    write_bin(opt.frame_dir + "/" + fn, img);
    double psnr = 0.0;
    if (!opt.frame_ref.empty()) {
        const std::string ref_path = opt.frame_ref + "/" + fn;
        if (file_exists(ref_path)) {
            const cmp_result r = compare_flat(read_bin(ref_path), img);
            const double mse = r.rms * r.rms;
            psnr = mse > 0.0 ? -10.0 * std::log10(mse) : 99.0;
        }
    }
    printf("f%02d            %10.6f %10.6f %10.3f %10.1f %10.1f\n", (int) f, lo, hi, psnr, ms, cms);
}

void decode_frames(oasis_vae * v, const std::vector<std::vector<float>> & lat, const options & opt) {
    std::filesystem::create_directories(opt.frame_dir);
    oasis_vae_graph * g = oasis_vae_decode_new(v, false);
    decode_table_header();
    for (size_t f = 0; f < lat.size(); ++f) {
        decode_one(v, g, lat[f], opt, (int64_t) f);
    }
    oasis_vae_graph_free(g);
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
        } else if (arg == "--vae") {
            opt.vae_model = next();
        } else if (arg == "--vae-parity") {
            opt.vae_parity = next();
        } else if (arg == "--vae-encode") {
            opt.vae_encode_in = next();
        } else if (arg == "--vae-decode") {
            opt.vae_decode_in = next();
        } else if (arg == "--vae-out") {
            opt.vae_out = next();
        } else if (arg == "--frame-dir") {
            opt.frame_dir = next();
        } else if (arg == "--frame-ref") {
            opt.frame_ref = next();
        } else if (arg == "--progress") {
            // one line per forward, flushed, so a wrapper can show the run while it goes
            opt.progress = true;
        } else if (arg == "--frame-stream") {
            // decode each frame when its window ends instead of all of them at the end
            opt.frame_stream = true;
        } else if (arg == "--layout-selftest") {
            opt.layout_selftest = true;
        } else if (arg == "--op-profile") {
            opt.op_profile = true;
        } else if (arg == "--htp-sweep") {
            opt.htp_sweep = true;
        } else if (arg == "--htp-sweep-quant") {
            opt.htp_sweep_quant = true;
        } else if (arg == "--smoke") {
            opt.smoke = true;
        } else if (arg == "--load-only") {
            opt.load_only = true;
        } else if (arg == "--help" || arg == "-h") {
            printf("usage: llama-oasis --model <gguf> --dit-parity <dir> [--cases T2,T4,T8]\n"
                   "                   [--rel R] [--cos C] [--op-profile]\n"
                   "       llama-oasis --model <gguf> --dit-parity <dir> --rollout [--frames N] [--steps N]\n"
                   "                   [--vae <gguf>] [--frame-dir <dir>] [--frame-ref <dir>]\n"
                   "                   [--progress] [--frame-stream]\n"
                   "       llama-oasis --model <gguf> --vae <gguf> --load-only [--dump <dir>]\n");
            return 0;
        } else {
            fprintf(stderr, "oasis: unknown argument %s\n", arg.c_str());
            return 2;
        }
    }
    if (opt.op_profile) {
        // the CPU backend prints the per op wall time for every graph it runs
        set_env("GGML_CPU_OP_TIMING", "1");
    }
    if (opt.layout_selftest) {
        if (opt.vae_model.empty()) {
            fprintf(stderr, "oasis: --layout-selftest needs --vae\n");
            return 2;
        }
        return run_layout_selftest(opt);
    }
    if (opt.load_only) {
        if (opt.model.empty() || opt.vae_model.empty()) {
            fprintf(stderr, "oasis: --load-only needs --model and --vae\n");
            return 2;
        }
        return run_load_only(opt);
    }
    if (!opt.vae_parity.empty()) {
        if (opt.vae_model.empty()) {
            fprintf(stderr, "oasis: --vae-parity needs --vae\n");
            return 2;
        }
        return run_vae_parity(opt);
    }
    if (!opt.vae_encode_in.empty()) {
        if (opt.vae_model.empty()) {
            fprintf(stderr, "oasis: --vae-encode needs --vae\n");
            return 2;
        }
        return run_vae_encode(opt);
    }
    if (!opt.vae_decode_in.empty()) {
        if (opt.vae_model.empty()) {
            fprintf(stderr, "oasis: --vae-decode needs --vae\n");
            return 2;
        }
        return run_vae_decode(opt);
    }
    if (opt.htp_sweep) {
        return oasis_htp_sweep(8);
    }
    if (opt.htp_sweep_quant) {
        return oasis_htp_sweep_quant(8);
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
