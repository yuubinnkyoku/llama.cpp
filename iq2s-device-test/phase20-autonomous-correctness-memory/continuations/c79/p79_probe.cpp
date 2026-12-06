// Phase 79 probe: read back the staged activation of the IQ3_S tiled matmul.
// A is M x K of the type under test, B is K x N, out[r][n] = sum_k w[r][k] * b[k][n].
//   id    one nonzero per column at kof(n) = n
//   dup   columns 0 and 1 hold the same varied data, other columns are zero
// The debug build of the backend copies 256 B of the staged activation of act
// column 0 and 1 into the last two rows of out, so the probe prints them as hex.
// Usage: p79_probe <name> <pattern> <M> <K> <N>
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-hexagon/htp/htp-tensor.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

static void fill_iq3_xxs(uint8_t * blk, int r) {
    const uint32_t d_bits = fp32_to_fp16_bits(1.0f + 0.03125f * (float) (r & 31));
    memcpy(blk, &d_bits, 2);
    for (int g = 0; g < 8; g++) {
        for (int j = 0; j < 8; j++) {
            blk[2 + 8 * g + j] = (uint8_t) ((r * 37 + g * 19 + j * 7) & 0xFF);
        }
        uint32_t aux = 0;
        for (int l = 0; l < 4; l++) {
            aux |= ((uint32_t) ((r * 23 + g * 11 + l * 3) & 0x7F)) << (7 * l);
        }
        aux |= ((uint32_t) ((r * 5 + g) & 0x0F)) << 28;
        memcpy(blk + 2 + 64 + 4 * g, &aux, 4);
    }
}

static void fill_iq3_s(uint8_t * blk, int r) {
    const uint32_t d_bits = fp32_to_fp16_bits(1.0f + 0.03125f * (float) (r & 31));
    memcpy(blk, &d_bits, 2);
    for (int g = 0; g < 8; g++) {
        for (int j = 0; j < 8; j++) {
            blk[2 + 8 * g + j] = (uint8_t) ((r * 41 + g * 23 + j * 13) & 0xFF);
        }
        blk[2 + 64 + g] = (uint8_t) ((r * 29 + g * 7) & 0xFF);
        for (int l = 0; l < 4; l++) {
            blk[2 + 72 + 4 * g + l] = (uint8_t) ((r * 61 + g * 31 + l * 17) & 0xFF);
        }
    }
    for (int g = 0; g < 8; g += 2) {
        blk[2 + 104 + g / 2] = (uint8_t) (((r * 3 + g) & 0x0F) | (((r * 7 + g) & 0x0F) << 4));
    }
}

static void dump_hex(const char * tag, const float * p, int n_f32) {
    const uint8_t * b = (const uint8_t *) p;
    printf("  %s", tag);
    for (int i = 0; i < n_f32 * 4; i++) {
        if ((i % 32) == 0) {
            printf("\n   ");
        }
        printf(" %02x", b[i]);
    }
    printf("\n");
}

int main(int argc, char ** argv) {
    const char * name    = (argc > 1) ? argv[1] : "iq3_s";
    const char * pattern = (argc > 2) ? argv[2] : "dup";
    const int    M       = (argc > 3) ? atoi(argv[3]) : 64;
    const int    K       = (argc > 4) ? atoi(argv[4]) : 256;
    const int    N       = (argc > 5) ? atoi(argv[5]) : 256;

    ggml_type type = GGML_TYPE_IQ3_S;
    size_t block_bytes = 110;
    void (*fill)(uint8_t *, int) = fill_iq3_s;
    if (strcmp(name, "iq3_xxs") == 0) {
        type = GGML_TYPE_IQ3_XXS;
        block_bytes = 98;
        fill = fill_iq3_xxs;
    }

    const bool is_dup = (strcmp(pattern, "dup") == 0);

    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (strstr(ggml_backend_dev_name(d), "HTP") != nullptr) {
            dev = d;
        }
    }
    if (!dev) { printf("no HTP device\n"); return 1; }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) { printf("backend init failed\n"); return 1; }

    ggml_init_params ip = { 1024 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * a = ggml_new_tensor_2d(ctx, type, K, M);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);

    std::vector<uint8_t> a_data((size_t) ggml_nbytes(a));
    for (int r = 0; r < M; r++) {
        fill(a_data.data() + (size_t) r * block_bytes, r);
    }
    std::vector<float> b_data((size_t) K * N, 0.0f);
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            if (is_dup) {
                if (n < 2) {
                    b_data[(size_t) n * K + k] = sinf(0.37f * (float) k) * 3.0f;
                }
            } else {
                if (n == k) {
                    b_data[(size_t) n * K + k] = 1.0f;
                }
            }
        }
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { printf("%s %s M=%d K=%d N=%d ALLOC_FAIL\n", name, pattern, M, K, N); return 1; }
    ggml_backend_tensor_set(a, a_data.data(), 0, a_data.size());
    ggml_backend_tensor_set(b, b_data.data(), 0, b_data.size() * sizeof(float));

    std::vector<float> sent((size_t) M * N, 12345.0f);
    ggml_backend_tensor_set(out, sent.data(), 0, sent.size() * sizeof(float));

    {
        std::vector<float> b_pre((size_t) K * N, 0.0f);
        ggml_backend_tensor_get(b, b_pre.data(), 0, b_pre.size() * sizeof(float));
        for (int n = 0; n < 2; n++) {
            printf("  pre%d[0..7]", n);
            for (int k = 0; k < 8; k++) printf(" %10.4f", b_pre[(size_t) n * K + k]);
            printf("\n");
        }
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got((size_t) M * N, 0.0f);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

    const ggml_type_traits * tt = ggml_get_type_traits(type);
    std::vector<float> w((size_t) K * M);
    tt->to_float(a_data.data(), w.data(), K * M);

    const int dump_rows = is_dup ? 2 : 0;
    int total_bad = 0;
    int bad_cols[16] = { 0 };
    int n_bad_cols = 0;
    int shown = 0;
    printf("%s %s M=%d K=%d N=%d\n", name, pattern, M, K, N);
    for (int n = 0; n < N - dump_rows; n++) {
        for (int r = 0; r < M; r++) {
            float ref = 0.0f;
            for (int k = 0; k < K; k++) {
                ref += w[(size_t) r * K + k] * b_data[(size_t) n * K + k];
            }
            const float g = got[(size_t) n * M + r];
            const float tol = is_dup ? 2e-2f : 1e-3f;
            if (fabsf(g - ref) <= tol * fabsf(ref) + 1e-4f) {
                continue;
            }
            total_bad++;
            if (n_bad_cols < 16 && (n_bad_cols == 0 || bad_cols[n_bad_cols - 1] != n)) {
                bad_cols[n_bad_cols++] = n;
            }
            if (shown < 4) {
                printf("  bad r=%2d n=%3d got=%12.4f ref=%12.4f\n", r, n, g, ref);
                shown++;
            }
        }
    }
    printf("  total_bad=%d of %d  bad_cols:", total_bad, (N - dump_rows) * M);
    for (int i = 0; i < n_bad_cols; i++) {
        printf(" %d", bad_cols[i]);
    }
    printf("\n");

    if (is_dup) {
        std::vector<float> b_back((size_t) K * N, 0.0f);
        ggml_backend_tensor_get(b, b_back.data(), 0, b_back.size() * sizeof(float));
        for (int n = 0; n < 2; n++) {
            printf("  bback%d[0..7]", n);
            for (int k = 0; k < 8; k++) printf(" %10.4f", b_back[(size_t) n * K + k]);
            printf("\n");
        }
        {
            int bad = 0;
            size_t first = 0;
            size_t last  = 0;
            for (size_t i = 0; i < b_back.size(); i++) {
                if (b_back[i] != b_data[i]) {
                    if (bad == 0) {
                        first = i;
                    }
                    last = i;
                    bad++;
                }
            }
            printf("  b_diff n=%d of %d first=%zu last=%zu\n", bad, (int) b_back.size(), first, last);
            if (bad > 0) {
                printf("  b_diff bytes first=%zu last=%zu\n", first * 4, (last + 1) * 4);
            }
        }

        // The debug backend copies 256 B of the staged act of column 0 and 1 into
        // the last two rows, one row each.
        const float * act0 = got.data() + (size_t) (N - 2) * M;
        const float * act1 = got.data() + (size_t) (N - 1) * M;
        for (int i = 0; i < M; i += 8) {
            printf("  raw0[%2d..%2d]", i, i + 7);
            for (int j = 0; j < 8; j++) printf(" %10.4f", act0[i + j]);
            printf("\n");
        }
        for (int i = 0; i < M; i += 8) {
            printf("  raw1[%2d..%2d]", i, i + 7);
            for (int j = 0; j < 8; j++) printf(" %10.4f", act1[i + j]);
            printf("\n");
        }
        const int same = memcmp(act0, act1, (size_t) M * 4) == 0;
        float max_rel = 0.0f;
        for (int r = 0; r < M; r++) {
            const float x = got[(size_t) 0 * M + r];
            const float y = got[(size_t) 1 * M + r];
            const float d = fabsf(x - y) / (fabsf(y) + 1e-6f);
            if (d > max_rel) max_rel = d;
        }
        printf("  col0_vs_col1_max_rel=%.6f\n", max_rel);
        printf("  act_same=%d out_n0_eq_n1=%d\n", same,
               memcmp(got.data(), got.data() + M, (size_t) M * 4) == 0);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}
