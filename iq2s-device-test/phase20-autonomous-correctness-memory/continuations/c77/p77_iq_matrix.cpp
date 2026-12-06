// Phase 77 probe: dequantize a whole 32 x 256 weight matrix of IQ2_S, IQ3_XXS or
// IQ3_S through the hexagon backend. A is 32 x 256 of the type under test, B is
// the 256 x 256 identity, so out[r][n] must equal the dequantized w[r][n].
// Prints the per row mismatch count and, for the first wrong columns, where the
// value did come from. Also prints the tile sizes the host and DSP share.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-hexagon/htp/htp-tensor.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static const int K = 256;
static const int M = 32;
static const int N = 256;

static uint32_t fp32_to_fp16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 31) & 1;
    int32_t  exp  = (int32_t) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (exp <= 0) {
        return sign << 15;
    }
    if (exp >= 31) {
        return (sign << 15) | (31 << 10);
    }
    uint32_t keep = mant >> 13;
    uint32_t rest = mant & 0x1FFF;
    if (rest > 0x1000 || (rest == 0x1000 && (keep & 1))) {
        keep++;
        if (keep == 0x400) {
            keep = 0;
            exp++;
            if (exp >= 31) {
                return (sign << 15) | (31 << 10);
            }
        }
    }
    return (sign << 15) | ((uint32_t) exp << 10) | keep;
}

// block_iq2_s: d (2 B), qs[64] (32 index bytes, 32 sign bytes), qh[8], scales[8]
static void fill_iq2_s(uint8_t * blk, int r, bool uniform) {
    const uint32_t d_bits = fp32_to_fp16_bits(1.0f + 0.03125f * (float) r);
    memcpy(blk, &d_bits, 2);
    for (int g = 0; g < 8; g++) {
        for (int l = 0; l < 4; l++) {
            blk[2 + 4 * g + l]       = uniform ? 0 : (uint8_t) ((r * 73 + g * 29 + l * 11) & 0xFF);
            blk[2 + 32 + 4 * g + l]  = uniform ? 0 : (uint8_t) ((r * 51 + g * 17 + l * 5) & 0xFF);
        }
        blk[2 + 64 + g] = uniform ? 0 : (uint8_t) ((r * 13 + g * 7) & 0xFF);
        blk[2 + 72 + g] = uniform ? 0 : (uint8_t) ((r & 0x0F) | (((r * 3 + g) & 0x0F) << 4));
    }
}

// block_iq3_xxs: d (2 B), qs[96] (64 index bytes, 32 bytes of scale and sign indices)
static void fill_iq3_xxs(uint8_t * blk, int r, bool uniform) {
    const uint32_t d_bits = fp32_to_fp16_bits(1.0f + 0.03125f * (float) r);
    memcpy(blk, &d_bits, 2);
    for (int g = 0; g < 8; g++) {
        for (int j = 0; j < 8; j++) {
            blk[2 + 8 * g + j] = uniform ? 0 : (uint8_t) ((r * 37 + g * 19 + j * 7) & 0xFF);
        }
        uint32_t aux = 0;
        for (int l = 0; l < 4; l++) {
            aux |= (uniform ? 0u : ((uint32_t) ((r * 23 + g * 11 + l * 3) & 0x7F))) << (7 * l);
        }
        aux |= (uniform ? 0u : ((uint32_t) ((r * 5 + g) & 0x0F))) << 28;
        memcpy(blk + 2 + 64 + 4 * g, &aux, 4);
    }
}

// block_iq3_s: d (2 B), qs[64] (indices), qh[8], signs[32], scales[4]
static void fill_iq3_s(uint8_t * blk, int r, bool uniform) {
    const uint32_t d_bits = fp32_to_fp16_bits(1.0f + 0.03125f * (float) r);
    memcpy(blk, &d_bits, 2);
    for (int g = 0; g < 8; g++) {
        for (int j = 0; j < 8; j++) {
            blk[2 + 8 * g + j] = uniform ? 0 : (uint8_t) ((r * 41 + g * 23 + j * 13) & 0xFF);
        }
        blk[2 + 64 + g] = uniform ? 0 : (uint8_t) ((r * 29 + g * 7) & 0xFF);
        for (int l = 0; l < 4; l++) {
            blk[2 + 72 + 4 * g + l] = uniform ? 0 : (uint8_t) ((r * 61 + g * 31 + l * 17) & 0xFF);
        }
    }
    for (int g = 0; g < 8; g += 2) {
        blk[2 + 104 + g / 2] = uniform ? 0 : (uint8_t) (((r * 3 + g) & 0x0F) | (((r * 7 + g) & 0x0F) << 4));
    }
}

static void run_case(ggml_backend_t backend, ggml_type type, const char * name, size_t block_bytes,
                     void (*fill)(uint8_t *, int, bool), bool uniform) {
    ggml_init_params ip = { 256 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * a = ggml_new_tensor_2d(ctx, type, K, M);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);

    std::vector<uint8_t> a_data((size_t) ggml_nbytes(a));
    for (int r = 0; r < M; r++) {
        fill(a_data.data() + (size_t) r * block_bytes, r, uniform);
    }

    std::vector<float> b_data((size_t) K * N, 0.0f);
    for (int n = 0; n < N; n++) {
        b_data[(size_t) n * K + n] = 1.0f;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { printf("%-10s ALLOC_FAIL\n", name); ggml_free(ctx); return; }
    ggml_backend_tensor_set(a, a_data.data(), 0, a_data.size());
    ggml_backend_tensor_set(b, b_data.data(), 0, b_data.size() * sizeof(float));

    // fill the device output with a sentinel: a value the kernel never writes stays 12345
    std::vector<float> sent((size_t) M * N, 12345.0f);
    ggml_backend_tensor_set(out, sent.data(), 0, sent.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got((size_t) M * N, 0.0f);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

    const ggml_type_traits * tt = ggml_get_type_traits(type);
    std::vector<float> w((size_t) K * M);
    tt->to_float(a_data.data(), w.data(), K * M);

    printf("== %s %s ==\n", name, uniform ? "uniform" : "vary");
    int total_bad = 0;
    for (int r = 0; r < M; r++) {
        int bad = 0;
        int shown = 0;
        for (int n = 0; n < N; n++) {
            const float ref = w[(size_t) r * K + n];
            const float g   = got[(size_t) n * M + r];
            if (fabsf(g - ref) <= 1e-3f * fabsf(ref) + 1e-4f) {
                continue;
            }
            bad++;
            if (shown < 2) {
                int best = -1;
                float best_diff = 1e30f;
                for (int n2 = 0; n2 < N; n2++) {
                    const float d2 = fabsf(g - w[(size_t) r * K + n2]);
                    if (d2 < best_diff) { best_diff = d2; best = n2; }
                }
                printf("  r=%2d n=%3d got=%9.4f ref=%9.4f  closest n=%3d (%9.4f, diff %g)\n",
                       r, n, g, ref, best, w[(size_t) r * K + best], best_diff);
                shown++;
            }
        }
        total_bad += bad;
        if (bad) {
            printf("  r=%2d bad=%3d d=%9.5f\n", r, bad, w[(size_t) r * K]);
        }
    }
    printf("  total_bad=%d of %d\n", total_bad, M * N);
    for (int r : { 0, 1 }) {
        printf("  ref row %d:", r);
        for (int n = 0; n < 12; n++) printf(" %8.3f", w[(size_t) r * K + n]);
        printf("\n  got row %d:", r);
        for (int n = 0; n < 12; n++) printf(" %8.3f", got[(size_t) n * M + r]);
        printf("\n");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void print_tile_sizes(const char * name, int type) {
    printf("tile %-8s size %5u padded %5u\n", name,
           htp_tensor_get_tile_size(type), htp_tensor_get_tile_padded_size(type));
}

int main(int argc, char ** argv) {
    print_tile_sizes("iq2_xs",  HTP_TYPE_IQ2_XS);
    print_tile_sizes("iq2_s",   HTP_TYPE_IQ2_S);
    print_tile_sizes("iq3_xxs", HTP_TYPE_IQ3_XXS);
    print_tile_sizes("iq3_s",   HTP_TYPE_IQ3_S);
    print_tile_sizes("q2_K",    HTP_TYPE_Q2_K);
    printf("scratch iq2 %d iq3 %d\n", HTP_TENSOR_TILE_SCRATCH_IQ2_XXS, HTP_TENSOR_TILE_SCRATCH_IQ3);
    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        printf("dev %zu: %s (%s)\n", i, ggml_backend_dev_name(d), ggml_backend_dev_description(d));
        if (strstr(ggml_backend_dev_name(d), "HTP") != nullptr) {
            dev = d;
        }
    }
    if (!dev) { printf("no HTP device\n"); return 1; }

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) { printf("backend init failed\n"); return 1; }

    // IQ3_S is disabled by default: pass "iq3_s" on the command line to run it
    const bool want_iq3_s = (argc > 1 && strcmp(argv[1], "iq3_s") == 0);
    for (bool uniform : { true, false }) {
        run_case(backend, GGML_TYPE_IQ2_S,   "iq2_s",   82,  fill_iq2_s,   uniform);
        run_case(backend, GGML_TYPE_IQ3_XXS, "iq3_xxs", 98,  fill_iq3_xxs, uniform);
        if (want_iq3_s) {
            run_case(backend, GGML_TYPE_IQ3_S, "iq3_s", 110, fill_iq3_s,   uniform);
        }
    }

    ggml_backend_free(backend);
    return 0;
}
