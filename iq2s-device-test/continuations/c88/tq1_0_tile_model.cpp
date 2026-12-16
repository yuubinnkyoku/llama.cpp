// Host model of the TQ1_0 tiled weight path.
//
// Checks, on the host:
//   1. htp_repack_tensor_tiled() maps every element to the plane/byte/field that the HVX kernel reads,
//      with the code assignment 0 = -1, 1 = 0, 2 = +1, and the FP16 d of the row at byte 2048.
//   2. htp_unpack_tensor_tiled() rebuilds the ggml blocks byte for byte.
//   3. A scalar replay of the kernel loop (same tile offsets, same vrmpy byte order, same d) gives the
//      same products as dequantize_row_tq1_0(), so the per-row d is not swapped between rows.
//
// Build (clang-cl + vcvars64, after the GGML_HEXAGON_STUB build):
//   clang-cl /std:c++17 /EHsc /O2 /I ggml/include /I ggml/src /I ggml/src/ggml-hexagon \
//     iq2s-device-test/continuations/c88/tq1_0_tile_model.cpp ggml/src/ggml-hexagon/htp-repack.cpp \
//     build-stub-ninja/ggml/src/ggml-base.lib /Fe:tq1_0_tile_model.exe
//   (copy the exe next to ggml-base.dll, or add build-stub-ninja/bin to PATH)

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include "htp-repack.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

static int n_fail = 0;

static void * aligned_alloc_128(size_t size) {
    const size_t bytes = (size + 127) & ~(size_t) 127;
#ifdef _WIN32
    void * ptr = _aligned_malloc(bytes, 128);
#else
    void * ptr = nullptr;
    if (posix_memalign(&ptr, 128, bytes) != 0) {
        return nullptr;
    }
#endif
    if (!ptr) {
        printf("FAIL: out of memory\n");
        exit(1);
    }
    memset(ptr, 0, bytes);
    return ptr;
}

// Deterministic byte stream, so a rerun of the test is comparable
static uint32_t g_seed = 0x12345678;

static uint8_t next_byte() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return (uint8_t) (g_seed >> 24);
}

// One ggml TQ1_0 block with encoder-valid bytes and a row dependent d, so a swapped d shows up
static void fill_block(block_tq1_0 * block, int row) {
    for (int m = 0; m < 48; m++) {
        int q = 0;
        for (int n = 0; n < 5; n++) {
            q = 3 * q + (next_byte() % 3);
        }
        block->qs[m] = (uint8_t) ((q * 256 + 242) / 243);
    }
    for (int m = 0; m < 4; m++) {
        int q = 0;
        for (int n = 0; n < 4; n++) {
            q = 3 * q + (next_byte() % 3);
        }
        block->qh[m] = (uint8_t) ((q * 3 * 256 + 242) / 243);
    }
    block->d = GGML_FP32_TO_FP16((float) (row % 32 + 1));
}

static void run(int64_t ne0, int64_t ne1) {
    printf("== ne0 %lld, ne1 %lld\n", (long long) ne0, (long long) ne1);

    ggml_init_params ip = { 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, ne0, ne1);

    const size_t raw_bytes = ggml_nbytes(t);
    const size_t row_size  = (size_t) (ne0 / QK_K) * sizeof(block_tq1_0);
    std::vector<uint8_t> raw(raw_bytes);
    for (int64_t r = 0; r < ne1; r++) {
        for (int64_t b = 0; b < ne0 / QK_K; b++) {
            block_tq1_0 block = {};
            fill_block(&block, (int) (r % 32));
            memcpy(&raw[(size_t) r * row_size + (size_t) b * sizeof(block)], &block, sizeof(block));
        }
    }

    const size_t tiled_row   = htp_tiled_row_size(GGML_TYPE_TQ1_0, ne0);
    const size_t tiled_bytes = tiled_row * ne1;
    printf("raw bytes %zu, tiled bytes %zu (+%.1f%%), 5.13 GB of TQ1_0 weights -> %.2f GiB\n", raw_bytes, tiled_bytes,
           100.0 * ((double) tiled_bytes / (double) raw_bytes - 1.0),
           5.1314688e9 * (double) tiled_bytes / (double) raw_bytes / (1024.0 * 1024.0 * 1024.0));
    if (tiled_bytes != (size_t) (ne1 / 32) * (size_t) (ne0 / 256) * HTP_TENSOR_TILE_SIZE_TQ1_0) {
        printf("FAIL: tiled size %zu does not match the tile grid\n", tiled_bytes);
        n_fail++;
        ggml_free(ctx);
        return;
    }

    void * tiled = aligned_alloc_128(tiled_bytes);
    t->data = tiled;
    htp_repack_tensor_tiled(t, raw.data(), raw_bytes);

    std::vector<float> ref((size_t) ne0 * ne1);
    dequantize_row_tq1_0((const block_tq1_0 *) raw.data(), ref.data(), ne0 * ne1);

    // 1 + 3: replay the kernel loop (tile grid, then 8 sub-tiles of 32 k, 8 groups of 4 k, byte j = k % 4)
    // and compare every element and the FP16 d with the ggml block
    int bad = 0;
    for (int64_t ct = 0; ct < ne1 / 32; ct++) {
        for (int64_t kt = 0; kt < ne0 / 256; kt++) {
            const uint8_t * tile = (const uint8_t *) tiled +
                ((size_t) ct * (size_t) (ne0 / 256) + (size_t) kt) * HTP_TENSOR_TILE_SIZE_TQ1_0;
            for (int row = 0; row < 32; row++) {
                const uint16_t d_tile = *(const uint16_t *) (tile + HTP_TENSOR_TILE_TQ1_0_CODE_BYTES + 2 * row);
                const uint16_t d_ref  = *(const uint16_t *) (raw.data() +
                    ((size_t) (ct * 32 + row) * (size_t) (ne0 / 256) + (size_t) kt) * sizeof(block_tq1_0) +
                    offsetof(block_tq1_0, d));
                if (d_tile != d_ref) {
                    if (bad < 5) {
                        printf("FAIL: ct %lld kt %lld row %d: d 0x%04x, block 0x%04x\n",
                               (long long) ct, (long long) kt, row, d_tile, d_ref);
                    }
                    bad++;
                }
                const float d = GGML_FP16_TO_FP32(d_ref);
                for (int sub = 0; sub < 8; sub++) {
                    for (int g = 0; g < 8; g++) {
                        const uint8_t * plane = tile + 2 * sub * 128 + (g >> 2) * 128;
                        for (int j = 0; j < 4; j++) {
                            const int k = sub * 32 + g * 4 + j;
                            const int w = (int) ((plane[row * 4 + j] >> (2 * (g & 3))) & 3) - 1;
                            const float got  = (float) w * d;
                            const float want = ref[(size_t) (ct * 32 + row) * ne0 + (size_t) kt * 256 + k];
                            if (got != want) {
                                if (bad < 5) {
                                    printf("FAIL: ct %lld kt %lld row %d k %d: model %g, dequant %g\n",
                                           (long long) ct, (long long) kt, row, k, (double) got, (double) want);
                                }
                                bad++;
                            }
                        }
                    }
                }
            }
        }
    }
    if (bad != 0) {
        printf("FAIL: %d element mismatches against dequantize_row_tq1_0\n", bad);
        n_fail++;
    } else {
        printf("PASS: every element and every d matches dequantize_row_tq1_0 (%lld elements)\n",
               (long long) (ne0 * ne1));
    }

    // 2: round trip
    std::vector<uint8_t> back(raw_bytes);
    htp_unpack_tensor_tiled(back.data(), t, 0, raw_bytes);
    if (memcmp(back.data(), raw.data(), raw_bytes) != 0) {
        size_t first = 0;
        while (first < raw_bytes && back[first] == raw[first]) {
            first++;
        }
        size_t n_diff = 0;
        for (size_t i = 0; i < raw_bytes; i++) {
            n_diff += back[i] != raw[i];
        }
        printf("FAIL: unpack round trip differs in %zu bytes, first at byte %zu (block %zu, offset %zu)\n",
               n_diff, first, first / sizeof(block_tq1_0), first % sizeof(block_tq1_0));
        n_fail++;
    } else {
        printf("PASS: unpack round trip is byte exact (%zu bytes)\n", raw_bytes);
    }

    // 3: one dot product per row over all of k, in the kernel order, with the per-tile d
    std::vector<int> act_q(ne0);
    for (int64_t k = 0; k < ne0; k++) {
        act_q[k] = (int) (next_byte() % 33) - 16;
    }
    double max_err = 0.0;
    for (int64_t r = 0; r < ne1; r++) {
        double sum = 0.0;
        for (int64_t kt = 0; kt < ne0 / 256; kt++) {
            const uint8_t * tile = (const uint8_t *) tiled +
                ((size_t) (r / 32) * (size_t) (ne0 / 256) + (size_t) kt) * HTP_TENSOR_TILE_SIZE_TQ1_0;
            const float d = GGML_FP16_TO_FP32(*(const uint16_t *) (tile + HTP_TENSOR_TILE_TQ1_0_CODE_BYTES + 2 * (r % 32)));
            int isum = 0;
            for (int sub = 0; sub < 8; sub++) {
                for (int g = 0; g < 8; g++) {
                    const uint8_t * plane = tile + 2 * sub * 128 + (g >> 2) * 128;
                    for (int j = 0; j < 4; j++) {
                        const int k = sub * 32 + g * 4 + j;
                        const int w = (int) ((plane[(r % 32) * 4 + j] >> (2 * (g & 3))) & 3) - 1;
                        isum += w * act_q[kt * 256 + k];
                    }
                }
            }
            sum += (double) isum * (double) d;
        }
        double want = 0.0;
        for (int64_t k = 0; k < ne0; k++) {
            want += (double) ref[(size_t) r * ne0 + k] * (double) act_q[k];
        }
        const double err = fabs(sum - want);
        if (err > max_err) {
            max_err = err;
        }
    }
    printf("%s: dot product replay max err %g\n", max_err < 1e-3 ? "PASS" : "FAIL", max_err);
    if (max_err >= 1e-3) {
        n_fail++;
    }

    ggml_free(ctx);
#ifdef _WIN32
    _aligned_free(tiled);
#else
    free(tiled);
#endif
}

int main() {
    run(2048, 64);   // 8 super-blocks, 2 column tiles
    run(5120, 128);  // the Loyal 6GB k (5120 = 20 super-blocks), 4 column tiles

    printf("%s\n", n_fail == 0 ? "ALL PASS" : "FAILURES");
    return n_fail == 0 ? 0 : 1;
}
