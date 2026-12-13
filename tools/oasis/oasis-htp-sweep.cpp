#include "oasis.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

// W4 task A: what one switch to the HTP costs and what that cost follows.
// One matmul per dispatch, at several shapes, and with several idle gaps in front of the
// dispatch. A parked DSP pays its wake on every dispatch and a hot one does not, so the gap
// tells the two apart. The same driver times a one node CPU graph with and without a thread
// pool that outlives the graph, which is the CPU half of a switch.

namespace {

static constexpr int SWEEP_ITERS = 8;

static double sweep_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void sweep_fill(ggml_tensor * t, uint32_t seed) {
    std::vector<float> v((size_t) ggml_nelements(t));
    uint32_t s = seed;
    for (float & x : v) {
        s = s * 1664525u + 1013904223u;
        x = (float) (s >> 8) / 8388608.0f - 1.0f;
    }
    ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
}

// A single matmul on the HTP, dispatched `iters` times. The host does the same three steps the
// scheduler does for one switch: stage copy in, dispatch and wait, stage copy out.
static void sweep_mm(ggml_backend_t htp, const char * tag, int64_t k, int64_t m, int64_t n,
                     int iters, int64_t gap_ms) {
    ggml_init_params ip = { ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_set_name(w, "sweep.w");
    ggml_set_name(x, "sweep.x");
    ggml_set_name(y, "sweep.y");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, htp);
    if (buf == nullptr) {
        ggml_free(ctx);
        throw std::runtime_error("oasis: sweep allocation failed");
    }
    sweep_fill(w, 1);
    sweep_fill(x, 2);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    std::vector<float> xh((size_t) k * n, 0.5f);
    std::vector<float> yh((size_t) m * n, 0.0f);
    const size_t x_bytes = xh.size() * sizeof(float);
    const size_t y_bytes = yh.size() * sizeof(float);

    printf("sweep mm %s k %lld m %lld n %lld gap_ms %lld in_bytes %zu out_bytes %zu\n",
            tag, (long long) k, (long long) m, (long long) n, (long long) gap_ms, x_bytes, y_bytes);
    fflush(stdout);

    for (int i = 0; i < iters; ++i) {
        if (gap_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
        }
        const double t0 = sweep_now_ms();
        ggml_backend_tensor_set(x, xh.data(), 0, x_bytes);
        const double t1 = sweep_now_ms();
        ggml_backend_graph_compute(htp, gf);
        const double t2 = sweep_now_ms();
        ggml_backend_tensor_get(y, yh.data(), 0, y_bytes);
        const double t3 = sweep_now_ms();
        printf("sweep dispatch %s gap_ms %lld iter %d in_us %.1f compute_us %.1f out_us %.1f\n",
                tag, (long long) gap_ms, i, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0);
        fflush(stdout);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// Same dispatch, quantized weight. The weight is encoded with the same ggml encoder the
// converted GGUF uses, uploaded into a WEIGHTS buffer so the backend takes the tiled repack
// path the model takes, and timed with the real token count (144 = 2 frames x 72 tokens).
// Same dispatch, quantized weight. The weight is encoded with the same ggml encoder the
// converted GGUF uses, uploaded into a WEIGHTS buffer so the backend takes the tiled repack
// path the model takes, and timed with the real token count (144 = 2 frames x 72 tokens).
static void sweep_mm_typed(ggml_backend_t htp, const char * tag, ggml_type wtype, int64_t k, int64_t m,
                           int64_t n, int iters) {
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(ip);
    ggml_context * ctx_w = ggml_init(ip);

    // The weight lives in its own context and buffer: WEIGHTS usage is what makes the backend
    // repack the tiled layout on upload, and the model keeps activations out of that buffer.
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w, wtype, k, m);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_set_name(w, "sweepq.w");
    ggml_set_name(x, "sweepq.x");
    ggml_set_name(y, "sweepq.y");

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, htp);
    ggml_backend_buffer_t buf_a = ggml_backend_alloc_ctx_tensors(ctx, htp);
    if (buf_w == nullptr || buf_a == nullptr) {
        ggml_free(ctx_w);
        ggml_free(ctx);
        throw std::runtime_error("oasis: sweep allocation failed");
    }
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> wf((size_t) (k * m));
    uint32_t s = 7;
    for (float & v : wf) {
        s = s * 1664525u + 1013904223u;
        v = ((float) (s >> 8) / 8388608.0f - 1.0f) * 0.02f;
    }
    std::vector<uint8_t> wq;
    size_t wbytes = 0;
    if (wtype == GGML_TYPE_F32) {
        wbytes = wf.size() * sizeof(float);
        ggml_backend_tensor_set(w, wf.data(), 0, wbytes);
    } else {
        const size_t row_size = ggml_row_size(wtype, k);
        wq.resize(row_size * (size_t) m);
        ggml_quantize_chunk(wtype, wf.data(), wq.data(), 0, m, k, nullptr);
        wbytes = ggml_nbytes(w);
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    }
    sweep_fill(x, 2);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    printf("sweep mmtype %s %s k %lld m %lld n %lld w_mib %.2f tiled_mib %.2f\n", tag, ggml_type_name(wtype),
            (long long) k, (long long) m, (long long) n, (double) wbytes / (1024.0 * 1024.0),
            (double) ggml_backend_buffer_get_size(buf_w) / (1024.0 * 1024.0));
    fflush(stdout);

    std::vector<float> xh((size_t) (k * n), 0.5f);
    std::vector<float> yh((size_t) (m * n), 0.0f);
    for (int i = 0; i < iters; ++i) {
        const double t0 = sweep_now_ms();
        ggml_backend_tensor_set(x, xh.data(), 0, xh.size() * sizeof(float));
        const double t1 = sweep_now_ms();
        ggml_backend_graph_compute(htp, gf);
        const double t2 = sweep_now_ms();
        ggml_backend_tensor_get(y, yh.data(), 0, yh.size() * sizeof(float));
        const double t3 = sweep_now_ms();
        printf("sweep dispatch %s %s iter %d in_us %.1f compute_us %.1f out_us %.1f\n", tag,
                ggml_type_name(wtype), i, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0);
        fflush(stdout);
    }

    ggml_backend_buffer_free(buf_a);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
}

// The rotation in the model is a 2x2 matmul over a 4-D view whose inner axis has a 2 element
// stride, so the operand is not contiguous. Same op, same K, different layout than the rope2
// case above, which is the point of the pair.
static void sweep_mm_rope2_strided(ggml_backend_t htp, int iters) {
    const int64_t n_embd = 1024, tokens = 144, T = 2;

    ggml_init_params ip = { ggml_tensor_overhead() * 6 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * xp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, tokens, T);
    ggml_tensor * x2 = ggml_view_4d(ctx, xp, 2, n_embd / 2, tokens, T, xp->nb[0] * 2, xp->nb[1], xp->nb[2], 0);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
    ggml_tensor * y  = ggml_mul_mat(ctx, w, x2);
    ggml_set_name(xp, "sweep.rope2st.xp");
    ggml_set_name(x2, "sweep.rope2st.x2");
    ggml_set_name(w,  "sweep.rope2st.w");
    ggml_set_name(y,  "sweep.rope2st.y");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, htp);
    if (buf == nullptr) {
        ggml_free(ctx);
        throw std::runtime_error("oasis: sweep allocation failed");
    }
    sweep_fill(xp, 5);
    sweep_fill(w, 6);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    printf("sweep mm rope2strided k 2 m 2 n %lld gap_ms 0\n", (long long) (n_embd / 2 * tokens * T));
    fflush(stdout);
    for (int i = 0; i < iters; ++i) {
        const double t0 = sweep_now_ms();
        ggml_backend_graph_compute(htp, gf);
        const double t1 = sweep_now_ms();
        printf("sweep dispatch rope2strided gap_ms 0 iter %d in_us 0.0 compute_us %.1f out_us 0.0\n",
                i, (t1 - t0) * 1000.0);
        fflush(stdout);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// One node CPU graph, which is what most CPU segments of a split graph are. `pool` keeps the
// thread pool alive across the graphs, so the difference against the disposable pool the
// backend builds per graph is the fixed cost of one CPU segment.
static void sweep_cpu(ggml_backend_t cpu, bool pool, int n_threads, int iters) {
    const int64_t nelem = 256 * 1024;

    ggml_init_params ip = { ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nelem);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nelem);
    ggml_tensor * y = ggml_add(ctx, a, b);
    ggml_set_name(a, "sweep.a");
    ggml_set_name(b, "sweep.b");
    ggml_set_name(y, "sweep.cpu.y");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (buf == nullptr) {
        ggml_free(ctx);
        throw std::runtime_error("oasis: sweep cpu allocation failed");
    }
    sweep_fill(a, 3);
    sweep_fill(b, 4);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_threadpool * tp = nullptr;
    if (pool) {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
        tp = ggml_threadpool_new(&tpp);
        if (tp == nullptr) {
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            throw std::runtime_error("oasis: sweep thread pool creation failed");
        }
        ggml_backend_cpu_set_threadpool(cpu, tp);
    }

    printf("sweep cpu pool %d n_threads %d elems %lld\n", pool ? 1 : 0, n_threads, (long long) nelem);
    fflush(stdout);

    for (int i = 0; i < iters; ++i) {
        const double t0 = sweep_now_ms();
        ggml_backend_graph_compute(cpu, gf);
        const double t1 = sweep_now_ms();
        printf("sweep cpudispatch pool %d iter %d compute_us %.1f\n", pool ? 1 : 0, i, (t1 - t0) * 1000.0);
        fflush(stdout);
    }

    if (pool) {
        ggml_backend_cpu_set_threadpool(cpu, nullptr);
        ggml_threadpool_free(tp);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

} // namespace

int oasis_htp_sweep(int iters) {    ggml_backend_load_all();

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu == nullptr) {
        fprintf(stderr, "oasis: failed to init the CPU backend\n");
        return 1;
    }
    ggml_backend_t htp = oasis_htp_backend_init();
    if (htp == nullptr) {
        fprintf(stderr, "oasis: the sweep needs the HTP backend\n");
        ggml_backend_free(cpu);
        return 1;
    }
    const int n_threads = oasis_cpu_thread_count();
    ggml_backend_cpu_set_n_threads(cpu, n_threads);
    printf("sweep iters %d cpu_threads %d\n", iters, n_threads);
    fflush(stdout);

    try {
        // size dependence: the same dispatch at the shapes the DiT graph uses, plus the 2x2
        // rope rotation that the W3 run kept on the CPU
        sweep_mm(htp, "rope2", 2, 2, 1024, iters, 0);
        sweep_mm_rope2_strided(htp, iters);
        sweep_mm(htp, "proj", 1024, 1024, 128, iters, 0);
        sweep_mm(htp, "qkv", 1024, 3072, 128, iters, 0);
        sweep_mm(htp, "fc1", 1024, 4096, 128, iters, 0);
        sweep_mm(htp, "fc2", 4096, 1024, 128, iters, 0);
        sweep_mm(htp, "one_token", 1024, 1024, 1, iters, 0);
        sweep_mm(htp, "wide", 1024, 4096, 512, iters, 0);

        // idle gap: the DSP stops polling after about 10 ms without a batch
        sweep_mm(htp, "proj", 1024, 1024, 128, iters, 2);
        sweep_mm(htp, "proj", 1024, 1024, 128, iters, 5);
        sweep_mm(htp, "proj", 1024, 1024, 128, iters, 10);
        sweep_mm(htp, "proj", 1024, 1024, 128, iters, 15);
        sweep_mm(htp, "proj", 1024, 1024, 128, iters, 26);
        sweep_mm(htp, "proj", 1024, 1024, 128, iters, 50);

        sweep_cpu(cpu, false, n_threads, iters);
        sweep_cpu(cpu, true, n_threads, iters);
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
        ggml_backend_free(htp);
        ggml_backend_free(cpu);
        return 1;
    }

    printf("sweep done\n");
    ggml_backend_free(htp);
    ggml_backend_free(cpu);
    return 0;
}

// W5: does a quantized weight make the DSP kernel cheaper at the shapes the DiT uses? One
// matmul per dispatch, the five weight shapes of the model, five weight types. The token
// count is the model's (2 frames x 72 tokens); the conditioning matmuls run one token, so
// they are listed with n = 1 and cost what their bytes cost.
int oasis_htp_sweep_quant(int iters) {
    ggml_backend_load_all();

    ggml_backend_t htp = oasis_htp_backend_init();
    if (htp == nullptr) {
        fprintf(stderr, "oasis: the quant sweep needs the HTP backend\n");
        return 1;
    }
    printf("sweepq iters %d\n", iters);
    fflush(stdout);

    struct shape { const char * tag; int64_t k; int64_t m; int64_t n; };
    const shape shapes[] = {
        { "fc1",   1024, 4096, 144 },
        { "fc2",   4096, 1024, 144 },
        { "qkv",   1024, 3072, 144 },
        { "out",   1024, 1024, 144 },
        { "adaLN", 1024, 6144,   1 },
    };
    const ggml_type types[] = {
        GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S,
    };

    try {
        for (const shape & s : shapes) {
            for (ggml_type t : types) {
                if (s.k % ggml_blck_size(t) != 0) {
                    continue;
                }
                sweep_mm_typed(htp, s.tag, t, s.k, s.m, s.n, iters);
            }
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
        ggml_backend_free(htp);
        return 1;
    }

    printf("sweepq done\n");
    ggml_backend_free(htp);
    return 0;
}
