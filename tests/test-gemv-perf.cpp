// Phase 70: single typed GEMV throughput.
//
// One token through one quantized weight matrix, timed on its own, so the kernel
// can be compared against memory bandwidth instead of guessed at from a decode
// step. The shapes are real ones from the 27B model, not round numbers.
//
// For each (type, shape) this prints us per call, bytes read and GB/s. A GEMV
// reads the whole weight matrix once, so bytes = rows * reduction * type size /
// block size, and GB/s is that over the measured time.
//
// Usage: test-gemv-perf [n_threads] [iterations]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct shape {
    int64_t k;  // output rows (ne1 of src0)
    int64_t n;  // reduction length (ne0 of src0)
};

static float * gen_rand_f32(int64_t n) {
    float * data = (float *) malloc(n * sizeof(float));
    for (int64_t i = 0; i < n; ++i) {
        data[i] = (float) rand() / (float) RAND_MAX - 0.5f;
    }
    return data;
}

static void fill_quant(struct ggml_tensor * t, const float * src, int64_t rows, int64_t cols, enum ggml_type qtype) {
    void * q = malloc(ggml_nbytes(t));
    const float * imatrix = NULL;
    float * im = NULL;
    if (ggml_quantize_requires_imatrix(qtype)) {
        im = (float *) malloc(rows * cols * sizeof(float));
        for (int64_t i = 0; i < rows * cols; i++) {
            im[i] = 1.0f;
        }
        imatrix = im;
    }
    ggml_quantize_chunk(qtype, src, q, 0, rows, cols, imatrix);
    ggml_backend_tensor_set(t, q, 0, ggml_nbytes(t));
    free(q);
    free(im);
}

// Resolved through the registry so this links the same way whether or not the CPU
// backend is a separately loaded module.
static void cpu_set_n_threads(ggml_backend_t backend, int n_threads) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    void (* set_n_threads)(ggml_backend_t, int) =
        (void (*)(ggml_backend_t, int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (!set_n_threads) {
        fprintf(stderr, "ggml_backend_set_n_threads not available\n");
        exit(1);
    }
    set_n_threads(backend, n_threads);
}

static void bench_one(ggml_backend_t backend, enum ggml_type qtype, struct shape s, int n_iter) {
    size_t ctx_size = 512u * 1024u * 1024u;
    struct ggml_init_params ip = { /*.mem_size =*/ ctx_size, /*.mem_buffer =*/ NULL, /*.no_alloc =*/ true };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, qtype, s.n, s.k);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.n, 1);
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == NULL) {
        printf("GEMV_FAIL %s k %lld n %lld alloc\n", ggml_type_name(qtype), (long long) s.k, (long long) s.n);
        ggml_free(ctx);
        return;
    }

    int64_t n_el = s.k * s.n;
    float * host = gen_rand_f32(n_el);
    fill_quant(w, host, s.k, s.n, qtype);
    float * xh = gen_rand_f32(s.n);
    ggml_backend_tensor_set(x, xh, 0, s.n * sizeof(float));
    free(host);
    free(xh);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    const int warmup = 5;
    for (int i = 0; i < warmup; i++) {
        ggml_backend_graph_compute(backend, gf);
    }

    // Sub-batches rather than one long batch: the spread between them is the only
    // way to tell a real kernel result from a scheduler hiccup.
    const int n_sub  = 5;
    const int n_each = n_iter;
    double sub_us[16];
    if (n_sub > 16) {
        return;
    }
    for (int s = 0; s < n_sub; s++) {
        const int64_t t0 = ggml_time_us();
        for (int i = 0; i < n_each; i++) {
            ggml_backend_graph_compute(backend, gf);
        }
        sub_us[s] = (double) (ggml_time_us() - t0) / (double) n_each;
    }

    // insertion sort, small n
    for (int a = 1; a < n_sub; a++) {
        const double v = sub_us[a];
        int b = a - 1;
        while (b >= 0 && sub_us[b] > v) {
            sub_us[b + 1] = sub_us[b];
            b--;
        }
        sub_us[b + 1] = v;
    }
    const double us_min = sub_us[0];
    const double us_med = sub_us[n_sub / 2];
    const size_t bytes = ggml_nbytes(w);
    const double gbs_min = (double) bytes / (us_min * 1e-6) / 1e9;
    const double gbs_med = (double) bytes / (us_med * 1e-6) / 1e9;

    printf("GEMV type %-8s k %5lld n %5lld bytes %9zu us_min %8.1f us_med %8.1f GBps_min %6.2f GBps_med %6.2f spread %5.2f\n",
           ggml_type_name(qtype), (long long) s.k, (long long) s.n, bytes,
           us_min, us_med, gbs_min, gbs_med, us_med / us_min);
    fflush(stdout);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    int n_threads = argc > 1 ? atoi(argv[1]) : 6;
    int n_iter    = argc > 2 ? atoi(argv[2]) : 200;

    ggml_backend_load_all();

    ggml_backend_t backend = ggml_backend_init_by_name("CPU", NULL);
    if (backend == NULL) {
        fprintf(stderr, "GEMV_FAIL no CPU backend\n");
        return 1;
    }
    cpu_set_n_threads(backend, n_threads);

    printf("GEMV start threads %d iterations %d backend %s\n", n_threads, n_iter,
           ggml_backend_name(backend));

    // real shapes from the 27B model: ffn_gate/up 5120 x 17408, attn_qkv 5120 x 6144
    const struct shape shapes[] = {
        { 17408, 5120 },
        {  6144, 5120 },
    };
    const enum ggml_type types[] = {
        GGML_TYPE_IQ2_XXS,
        GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ1_M,
        GGML_TYPE_IQ2_S,
        GGML_TYPE_Q2_K,
    };

    for (size_t ti = 0; ti < sizeof(types) / sizeof(types[0]); ++ti) {
        for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
            bench_one(backend, types[ti], shapes[si], n_iter);
        }
    }

    printf("GEMV_DONE\n");
    ggml_backend_free(backend);
    return 0;
}
