// Identity probe for tiled quant matmul: MUL_MAT with an identity-like weight.
// Runs each tiled type through the HTP backend and computes the same graph on CPU,
// then counts mismatching output values.
//
// usage: probe_identity [-t type] [-b htp] [n_out n_in]
// default: all four types, HTP backend, 64 x 256

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string>

struct probe_type {
    ggml_type type;
    const char * name;
};

static float to_float(const float * p) { return *p; }

// reference matmul in float: src0 (ne0 = k, ne1 = rows) x src1 (k, n)
static void ref_mul_mat(const std::vector<float> & w, int rows, int k, const std::vector<float> & x, int n, std::vector<float> & out) {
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

int main(int argc, char ** argv) {
    int rows = 64;
    int k    = 256;
    int n    = 32;
    std::string only;
    std::string backend_name = "HTP0";

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-t") && i + 1 < argc) { only = argv[++i]; }
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) { backend_name = argv[++i]; }
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) { rows = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) { k = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) { n = atoi(argv[++i]); }
    }

    const probe_type types[] = {
        { GGML_TYPE_IQ2_XS,  "iq2_xs"  },
        { GGML_TYPE_IQ2_S,   "iq2_s"   },
        { GGML_TYPE_IQ3_XXS, "iq3_xxs" },
        { GGML_TYPE_IQ3_S,   "iq3_s"   },
    };

    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name.c_str());
    if (!dev) {
        fprintf(stderr, "backend %s not found\n", backend_name.c_str());
        return 2;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        fprintf(stderr, "backend init failed\n");
        return 2;
    }

    printf("probe: backend=%s rows=%d k=%d n=%d\n", backend_name.c_str(), rows, k, n);
    fflush(stdout);

    // identity-like weight: W[r*k+i] = 1 if (i % rows) == r else 0
    std::vector<float> w((size_t) rows * k, 0.0f);
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < k; i++) {
            if ((i % rows) == r) {
                w[(size_t) r * k + i] = 1.0f;
            }
        }
    }
    std::vector<float> x((size_t) n * k);
    for (int c = 0; c < n; c++) {
        for (int i = 0; i < k; i++) {
            x[(size_t) c * k + i] = (float) ((i * 7 + c * 13) % 17) - 8.0f;
        }
    }
    std::vector<float> ref;
    ref_mul_mat(w, rows, k, x, n, ref);

    int total_fail = 0;
    for (const auto & pt : types) {
        if (!only.empty() && only != pt.name) {
            continue;
        }

        struct ggml_init_params ip = { 1024 * 1024 * 8, nullptr, true };
        struct ggml_context * ctx = ggml_init(ip);
        struct ggml_context * ctx0 = ggml_init(ip);

        struct ggml_tensor * t_w = ggml_new_tensor_2d(ctx0, pt.type, k, rows);
        struct ggml_tensor * t_x = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, k, n);
        struct ggml_tensor * t_y = ggml_mul_mat(ctx0, t_w, t_x);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx0, backend);
        if (!buf) {
            fprintf(stderr, "%s: alloc failed\n", pt.name);
            ggml_free(ctx0);
            ggml_free(ctx);
            return 2;
        }

        // quantize the float weight into the target type (row-major over k)
        std::vector<char> qw(ggml_row_size(pt.type, k) * rows);
        const ggml_type_traits * traits = ggml_get_type_traits(pt.type);
        if (!traits) {
            fprintf(stderr, "%s: no from_float\n", pt.name);
            ggml_free(ctx0); ggml_free(ctx); return 2;
        }
        // dummy importance matrix (all ones), as test-backend-ops does
        std::vector<float> imatrix((size_t) k, 1.0f);
        ggml_quantize_chunk(pt.type, w.data(), qw.data(), 0, (int64_t) rows, (int64_t) k, imatrix.data());

        ggml_backend_tensor_set(t_w, qw.data(), 0, qw.size());
        ggml_backend_tensor_set(t_x, x.data(), 0, x.size() * sizeof(float));

        if (ggml_backend_supports_op(backend, t_y)) {
            printf("%s: supports_op = yes\n", pt.name);
        } else {
            printf("%s: supports_op = no (skip)\n", pt.name);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx0); ggml_free(ctx);
            continue;
        }
        fflush(stdout);

        ggml_cgraph * gf = ggml_new_graph(ctx0);
        ggml_build_forward_expand(gf, t_y);
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);

        std::vector<float> got((size_t) rows * n);
        ggml_backend_tensor_get(t_y, got.data(), 0, got.size() * sizeof(float));

        // compare. because the weight is quantized, compare to a reference computed
        // from the dequantized weight on CPU instead of the float weight.
        std::vector<float> dq((size_t) rows * k);
        // to_float dequantizes a single row of length k
        const size_t row_bytes = ggml_row_size(pt.type, k);
        for (int r = 0; r < rows; r++) {
            ggml_get_type_traits(pt.type)->to_float((const char *) qw.data() + (size_t) r * row_bytes, dq.data() + (size_t) r * k, k);
        }
        std::vector<float> ref_q;
        ref_mul_mat(dq, rows, k, x, n, ref_q);

        int mism = 0;
        double max_rel = 0.0;
        for (size_t i = 0; i < got.size(); i++) {
            double a = got[i];
            double b = ref_q[i];
            double rel = fabs(a - b) / (1.0 + fabs(b));
            const double abs_err = fabs(a - b);
            if (rel > 5e-2 && abs_err > 1e-2) {
                mism++;
                if (rel > max_rel) max_rel = rel;
                if (mism <= 8) {
                    printf("  idx=%zu got=%.9g ref=%.9g rel=%.4g\n", i, a, b, rel);
                }
            }
        }
        printf("%s: %zu values, %d mismatch (max_rel=%.3g)\n", pt.name, got.size(), mism, max_rel);
        fflush(stdout);
        total_fail += mism;

        ggml_backend_buffer_free(buf);
        ggml_free(ctx0);
        ggml_free(ctx);
    }

    ggml_backend_free(backend);
    printf("TOTAL mismatch = %d\n", total_fail);
    return total_fail == 0 ? 0 : 1;
}
