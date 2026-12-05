// Phase 75 debug probe: deterministic IQ2_XS blocks through the hexagon backend.
//
// Builds one 256x32 IQ2_XS weight matrix whose blocks are fully controlled
// (d, grid index, sign bits, scales), runs MUL_MAT against a 256x1 all-ones
// activation on the HTP backend, and compares with a dequantize+dot reference
// computed on the host from the same bytes.
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static const int K = 256;
static const int M = 32;

static void fill_block(uint8_t * blk, uint16_t d_bits, const uint16_t qs[32], const uint8_t scales[8]) {
    memcpy(blk, &d_bits, 2);
    memcpy(blk + 2, qs, 64);
    memcpy(blk + 66, scales, 8);
}

static void run_case(ggml_backend_t backend, const char * name, int index, int sign, int scale_lo, int scale_hi,
                     uint16_t d_bits, bool vary_index, float b_val = 1.0f, bool vary_scale = false, int cal = 0) {
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ2_XS, K, M);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);

    std::vector<uint8_t> a_data((size_t) ggml_nbytes(a));
    for (int r = 0; r < M; r++) {
        uint16_t qs[32];
        uint8_t scales[8];
        for (int g = 0; g < 8; g++) {
            for (int l = 0; l < 4; l++) {
                int idx = vary_index ? ((r * 32 + g * 4 + l) * 37) & 511 : index;
                uint16_t v = (uint16_t) (idx & 511);
                v |= (uint16_t) ((sign & 0x7F) << 9);
                qs[g * 4 + l] = v;
            }
            scales[g] = vary_scale ? (uint8_t) ((r & 0x7) | ((((r + 1) & 0x7)) << 4))
                                 : (uint8_t) ((scale_lo & 0xF) | ((scale_hi & 0xF) << 4));
            if (cal == 1) scales[g] = (uint8_t) (r & 0xF);        // low nibble only
            if (cal == 2) scales[g] = (uint8_t) ((r & 0xF) << 4); // high nibble only
        }
        fill_block(a_data.data() + (size_t) r * 74, d_bits, qs, scales);
    }
    std::vector<float> b_data(K, b_val);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { printf("%-22s ALLOC_FAIL\n", name); ggml_free(ctx); return; }
    ggml_backend_tensor_set(a, a_data.data(), 0, a_data.size());
    ggml_backend_tensor_set(b, b_data.data(), 0, b_data.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> got(M, 0.0f);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

    // reference: dequantize the same bytes on the host
    const ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_IQ2_XS);
    std::vector<float> w((size_t) K * M);
    tt->to_float(a_data.data(), w.data(), K * M);
    float ref0 = 0.0f;
    for (int k = 0; k < K; k++) ref0 += w[k];
    float ref1 = 0.0f;
    for (int k = 0; k < K; k++) ref1 += w[K + k];

    float maxdiff = 0.0f;
    for (int r = 0; r < M; r++) {
        float ref = 0.0f;
        for (int k = 0; k < K; k++) ref += w[(size_t) r * K + k];
        maxdiff = fmaxf(maxdiff, fabsf(got[r] - ref));
    }

    printf("%-22s idx=%3d sign=%02x sc=%d/%d d=%04x  got0=%12.5f ref0=%12.5f  got1=%12.5f ref1=%12.5f  maxdiff=%g\n",
           name, index, sign, scale_lo, scale_hi, d_bits, got[0], ref0, got[1], ref1, maxdiff);

    int n_ok = 0;
    for (int base = 0; base < M; base += 8) {
        printf("    ratio %2d:", base);
        for (int r = base; r < base + 8; r++) {
            float row_ref = 0.0f;
            for (int k = 0; k < K; k++) row_ref += w[(size_t) r * K + k];
            printf(" %6.2f", got[r] / row_ref);
        }
        printf("\n");
    }
    for (int r = 0; r < M; r++) {
        float row_ref = 0.0f;
        for (int k = 0; k < K; k++) row_ref += w[(size_t) r * K + k];
        if (fabsf(got[r] - row_ref) <= 1e-3f * fabsf(row_ref) + 1e-4f) n_ok++;
    }
    printf("  rows_ok=%d/%d\n", n_ok, M);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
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

    const uint16_t d_one = 0x3C00; // fp16 1.0
    run_case(backend, "idx0", 0, 0, 0, 0, d_one, false);
    run_case(backend, "idx511", 511, 0, 0, 0, d_one, false);
    run_case(backend, "idx256", 256, 0, 0, 0, d_one, false);
    run_case(backend, "sign7f", 0, 0x7F, 0, 0, d_one, false);
    run_case(backend, "sc_hi7", 0, 0, 0, 7, d_one, false);
    run_case(backend, "sc_lo3", 0, 0, 3, 0, d_one, false);
    run_case(backend, "vary", 0, 0, 0, 0, d_one, true);
    run_case(backend, "vary_sign", 0, 0x55, 1, 2, d_one, true);
    run_case(backend, "d_small", 0, 0, 0, 0, 0x2E66, false); // ~0.1
    run_case(backend, "act2", 0, 0, 0, 0, d_one, false, 2.0f);
    run_case(backend, "rowscale", 0, 0, 0, 0, d_one, false, 1.0f, true);
    run_case(backend, "d_zero", 0, 0, 0, 0, 0x0000, false);
    run_case(backend, "d_half", 0, 0, 0, 0, 0x3800, false);
    run_case(backend, "cal_lo", 0, 0, 0, 0, d_one, false, 1.0f, false, 1);
    run_case(backend, "cal_hi", 0, 0, 0, 0, d_one, false, 1.0f, false, 2);
    run_case(backend, "act2_d_small", 0, 0, 0, 0, 0x2E66, false, 2.0f);

    ggml_backend_free(backend);
    return 0;
}
