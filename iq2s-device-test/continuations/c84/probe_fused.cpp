// Fused MUL_MAT_NX probe: two MUL_MATs that share src1 (activation), so the
// hexagon backend can fuse them into one MUL_MAT_NX with mixed weight types.
//
// usage: probe_fused -a iq2_s -c iq3_s [-b HTP0] [-m 64] [-k 256] [-n 16]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void ref_mm(const std::vector<float> & w, int rows, int k, const std::vector<float> & x, int n, std::vector<float> & out) {
    out.assign((size_t) rows * n, 0.0f);
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < n; c++) {
            double acc = 0.0;
            for (int i = 0; i < k; i++) {
                acc += (double) w[(size_t) r * k + i] * (double) x[(size_t) c * k + i];
            }
            out[(size_t) r + (size_t) rows * c] = (float) acc;
        }
    }
}

static void deq_all(ggml_type type, const std::vector<char> & q, int rows, int k, std::vector<float> & out) {
    out.assign((size_t) rows * k, 0.0f);
    const size_t row_bytes = ggml_row_size(type, k);
    for (int r = 0; r < rows; r++) {
        ggml_get_type_traits(type)->to_float((const char *) q.data() + (size_t) r * row_bytes, out.data() + (size_t) r * k, k);
    }
}

static void quant_all(ggml_type type, const std::vector<float> & w, int rows, int k, std::vector<char> & q) {
    q.assign(ggml_row_size(type, k) * rows, 0);
    std::vector<float> imatrix((size_t) k, 1.0f);
    ggml_quantize_chunk(type, w.data(), q.data(), 0, rows, k, imatrix.data());
}

int main(int argc, char ** argv) {
    std::string a = "iq2_s";
    std::string c = "iq3_s";
    std::string backend_name = "HTP0";
    int m = 64, k = 256, n = 16;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-a") && i + 1 < argc) a = argv[++i];
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) c = argv[++i];
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) backend_name = argv[++i];
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) m = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n = atoi(argv[++i]);
    }

    auto type_of = [](const std::string & s) -> ggml_type {
        if (s == "iq2_xs")  return GGML_TYPE_IQ2_XS;
        if (s == "iq2_s")   return GGML_TYPE_IQ2_S;
        if (s == "iq3_xxs") return GGML_TYPE_IQ3_XXS;
        if (s == "iq3_s")   return GGML_TYPE_IQ3_S;
        if (s == "iq2_xxs") return GGML_TYPE_IQ2_XXS;
        if (s == "iq4_xs")  return GGML_TYPE_IQ4_XS;
        if (s == "q4_k")    return GGML_TYPE_Q4_K;
        return GGML_TYPE_F16;
    };
    const ggml_type ta = type_of(a);
    const ggml_type tc = type_of(c);

    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name.c_str());
    if (!dev) { fprintf(stderr, "backend %s not found\n", backend_name.c_str()); return 2; }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) { fprintf(stderr, "backend init failed\n"); return 2; }

    // deterministic weight/act data
    std::vector<float> wa((size_t) m * k), wc((size_t) m * k);
    for (int r = 0; r < m; r++) {
        for (int i = 0; i < k; i++) {
            wa[(size_t) r * k + i] = (float) (((r * 31 + i * 7) % 23) - 11) * 0.25f;
            wc[(size_t) r * k + i] = (float) (((r * 17 + i * 13) % 29) - 14) * 0.25f;
        }
    }
    std::vector<float> x((size_t) n * k);
    for (int ci = 0; ci < n; ci++) {
        for (int i = 0; i < k; i++) {
            x[(size_t) ci * k + i] = (float) (((i * 5 + ci * 11) % 19) - 9);
        }
    }
    std::vector<char> qa, qc;
    quant_all(ta, wa, m, k, qa);
    quant_all(tc, wc, m, k, qc);
    std::vector<float> da, dc;
    deq_all(ta, qa, m, k, da);
    deq_all(tc, qc, m, k, dc);
    std::vector<float> refa, refc;
    ref_mm(da, m, k, x, n, refa);
    ref_mm(dc, m, k, x, n, refc);

    struct ggml_init_params ip = { 1024 * 1024 * 16, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * t_wa = ggml_new_tensor_2d(ctx, ta, k, m);
    struct ggml_tensor * t_wc = ggml_new_tensor_2d(ctx, tc, k, m);
    struct ggml_tensor * t_x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    struct ggml_tensor * t_ya = ggml_mul_mat(ctx, t_wa, t_x);
    struct ggml_tensor * t_yc = ggml_mul_mat(ctx, t_wc, t_x);
    struct ggml_tensor * t_y  = ggml_add(ctx, t_ya, t_yc);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_wa, qa.data(), 0, qa.size());
    ggml_backend_tensor_set(t_wc, qc.data(), 0, qc.size());
    ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_y);
    if (!ggml_backend_supports_op(backend, t_ya) || !ggml_backend_supports_op(backend, t_yc)) {
        printf("%s+%s: supports_op = no (skip)\n", a.c_str(), c.c_str());
        return 0;
    }
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    std::vector<float> got((size_t) m * n);
    ggml_backend_tensor_get(t_y, got.data(), 0, got.size() * sizeof(float));

    int mism = 0;
    double max_rel = 0.0;
    for (size_t i = 0; i < got.size(); i++) {
        const double a_v = got[i];
        const double b_v = (double) refa[i] + (double) refc[i];
        const double rel = fabs(a_v - b_v) / (1.0 + fabs(b_v));
        if (rel > 5e-2 && fabs(a_v - b_v) > 1e-2) {
            mism++;
            if (rel > max_rel) max_rel = rel;
            if (mism <= 8) printf("  idx=%zu got=%.9g ref=%.9g rel=%.4g\n", i, a_v, b_v, rel);
        }
    }
    printf("fused %s+%s m=%d k=%d n=%d: %zu values, %d mismatch (max_rel=%.3g)\n", a.c_str(), c.c_str(), m, k, n, got.size(), mism, max_rel);

    // order-sensitive hash of the output, so two runs can be compared bitwise
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < got.size(); i++) {
        uint32_t bits = 0;
        memcpy(&bits, &got[i], sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ull;
    }
    printf("  out_hash=%016llx\n", (unsigned long long) hash);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return mism == 0 ? 0 : 1;
}
