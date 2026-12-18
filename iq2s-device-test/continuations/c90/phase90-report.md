# Phase 90: TQ1_0 HMX w8a8 経路 (実装と実機検証)

作業日: 2026-12-19 02:00-04:30 (JST)。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c88`。
ブランチ: `codex/c90-tq10-hmx-w8a8` (base: `codex/c88-tq10-tiled` の `00565813d` + c89 夜間追記 `010c7e629`)。

## 0. 判定サマリ

| 項目 | 判定 | 要点 |
| --- | --- | --- |
| HMX w8a8 rescale の実装 | **PASS** | `rescale_tq1_0_weight_superblock` + HMX 除外解除 + min_k 256 + raw_shift 3 |
| 数値ゲート (tbo test) | **PASS (41/41)** | 変更前と同じ 41/41 tests passed, 2/2 backends passed |
| tbo perf n=512 (prefill) | **PASS (55x)** | **840.19 GFLOPS -> 46.23 TFLOPS** (71566.79 -> 1300.80 us/run) |
| tbo perf n=8 | **PASS (2.36x)** | 879.88 GFLOPS -> 2.08 TFLOPS (1067.79 -> 451.70 us/run) |
| tbo perf n=1 (decode) | 変化なし | HVX のまま (219.28 us/run, 535.57 GFLOPS) |
| Loyal 6GB ngl 65 pp512 | **PASS (2.29x)** | 14.62 -> **33.55 t/s** (同じ CPU 上限 0.88 GHz で) |
| Loyal 6GB ngl 65 tg128 | 変化なし | 1.13 -> 1.03 t/s (HVX のまま、CPU 上限依存) |

**46 倍差は解消し、prefill では TQ1_0 が Q4_0 を上回った (同一 run: 1300.80 us vs 1443.39 us)。**

## 1. 実装 (4 files, +62/-7)

### 1.1 rescale_tq1_0_weight_superblock (htp/hmx-mm-w8a8-kernels.h)

TQ1_0 のタイル (32 行 x 256 列、2112 B = 2-bit コード 2048 B + FP16 d 64 B) を、
HMX w8a8 が読む int8 weight.b タイル (32 行 x 32 列、1024 B) と per-row scale/bias に変換する。

- **コード配置は Q2_0 と同一** (`plane = k/16`, `byte = row*4 + (k%4)`, `field = (k/4)%4`)。違うのはタイルの K 長 (256 列 vs 64 列)。
  よって 1 つの raw tile から **8 枚** の 32 列 int8 タイルを出す (`raw_tiles = tiles_per_group >> 3`)。
- コード値 0/1/2 は -1/0/+1 なので、`(code << 5) - 32 = 32 * (code-1)` に変えて
  `hmx_w8a8_rescale_pair_wb_ex` に渡す (Q2_0 と同じ shift 5)。scale 係数も `4.0f / 127.0f` (Q2_0 と同じ)。
  生値 -1..1 のまま round すると 1 bit の解像度しか残らないので shift が必要。
- d はオフセット 2048 の 1 ベクタ (`vptr[16]`) から `hmx_w8a8_m_b4_from_f16` で行ごとの m を作る。
  superblock (2048 列 = 8 タイル) の最大 |d| は `hmx_w8a8_inv127_from_max_f16` に渡す。
- 出力は `hmx_w8a8_emit_scales_and_bias(v_max_sf, 4/127, v_sum_w, v_l1_w, ...)`。

### 1.2 ほかの変更

| ファイル | 変更 |
| --- | --- |
| `htp/matmul-ops.h` | `htp_is_hmx_w8a8_weight_type` に HTP_TYPE_TQ1_0 を追加。`htp_hmx_w8a8_min_k(TQ1_0)` = 256 |
| `htp/matmul-hmx-w8a8.c` | `state.raw_shift` = 3 (KGROUP の 32 列 tile から raw 256 列 tile への shift) |
| `htp-kparams.cpp` | `htp_matmul_is_hmx_eligible` から TQ1_0 除外を削除。`htp_mm_use_fwht` では TQ1_0 を false に固定 |
| `htp/hmx-mm-w8a8-kernels.h` | impl 追加 + `resolve_int_weight_rescale_fns` に case 追加 |

FWHT 回転は TQ1_0 では無効に固定 (既定の auto では元々選ばれないが、`GGML_HEXAGON_MM_FWHT=2` でも false にした)。
TQ1_0 の w8a8 + FWHT は未テストのため。

### 1.3 stride の整合 (確認したこと)

`htp_tensor_get_tile_padded_size(TQ1_0)` = 2176 (2112 を 128 に切り上げ)。
グローバルの tiled 重みは 2112 stride で並ぶが、HMX w8a8 の `src_raw` は DMA (`dma_make_data(..., aligned_tile_size, tile_size, ...)`) で
**VTCM に 2176 stride でコピーしたもの**。rescale が `tile_stride = htp_tensor_get_tile_padded_size(TQ1_0)` を使うのは正しい
(Q2_0 の impl と同じ構造)。グローバルの `htp_tiled_row_size` (66 B/列 = 2112/32) はそのまま。

## 2. 数値ゲート (tbo test)

`test-backend-ops test -o MUL_MAT -b HTP0 -p 'type_a=tq1_0,'` (新バイナリで再実行):

```
  41/41 tests passed
2/2 backends passed
```

拒否 7 件は既知の bs=[3,2] (m=64, k=256) のみ。n=5,8,9,13,16 のケースは今回から HMX w8a8 経路に落ちる
(変更前はすべて HVX)。**41 件すべて CPU 参照と一致。**

## 3. tbo perf (HTP0, m=4096, k=14336)

| 形状 | Phase 89 HVX (us/run) | Phase 90 HMX w8a8 (us/run) | GFLOPS 前 -> 後 | 倍率 |
| --- | ---: | ---: | --- | ---: |
| n=1 (decode) | 221.71 | 219.28 | 529.70 -> 535.57 | 1.01x (HVX のまま) |
| n=8 | 1067.79 | **451.70** | 879.88 -> 2079.9 (2.08 TFLOPS) | **2.36x** |
| n=512 (prefill) | 71566.79 | **1300.80** | 840.19 -> **46230 (46.23 TFLOPS)** | **55.0x** |

同じ run の q4_0 (同じ HMX w8a8): n=512 1443.39 us / 41.66 TFLOPS、n=8 697.77 us / 1.35 TFLOPS、n=1 464.21 us / 252.99 GFLOPS。
**n=512 では TQ1_0 が Q4_0 より 1.11 倍速い** (変更前は 46 倍遅かった)。

- n<=4 は `HTP_MM_HMX_MIN_NROWS=4` のため HVX のまま (n=1 が変化しないのは想定どおり)
- n=8 は HMX w8a8 の最小行数のすぐ上で、行あたりの効率がまだ低い
- これで Phase 89 の「prefill 律速」の構造的課題は解消

## 4. Loyal 6GB (ngl 65, HMX w8a8 経路)

| 指標 | Phase 89 (HVX) | Phase 90 (w8a8) |
| --- | ---: | ---: |
| CPU 上限 | 0.88 GHz | 0.88 GHz (883200 kHz) |
| pp512 t/s | 14.62 (c3) | **33.55** (f1) |
| tg128 t/s | 1.13 (c3) | 1.03 (f1) |
| peak RSS | 0.64 GB | 0.93 GB |
| tz0 start->end | 39 -> 37 C | 28 -> 32 C |
| wall s | 541 | 462 |

- 同じ CPU 上限 0.88 GHz の条件で **pp512 が 2.29 倍**。33.55 t/s は Phase 89 の ngl 65 最良 (14.81, cap 2.11 GHz) の 2.3 倍
- tg128 は 1.03 (c3 の 1.13 と同水準)。decode は HVX 経路 (n=1) のままなので、上げ幅は無い
- `MUL_MAT_NX` (ffn gate+up 融合) の w8a8 経路も 512 トークンの pp を完走し、エラーなし

## 5. 残り・次の候補

1. **フルクロック (3.63 GHz) での再測**: 今夜の CPU 上限は 0.88 GHz (f1) と 2.11 GHz (d1) のみ。pp の 33.55 は cap に依存しない (HTP 律速) が、tg は cap 依存なので 3.63 GHz で取り直したい
2. **ngl 65 を既定に**: Phase 89 の結論
3. **HMX w8a8 の数値誤差の定量**: tbo の pass/fail のみ。perplexity などは未評価 (スコープ外)
4. **MUL_MAT_ID は未検証** (TQ1_0 の MoE。Loyal は dense)
5. `GGML_HEXAGON_MM_FWHT=2` を使う場合は TQ1_0 では FWHT が効かない (無効に固定した)

## 6. 成果物

| 物 | 場所 |
| --- | --- |
| 実装 | `ggml/src/ggml-hexagon/{htp-kparams.cpp, htp/hmx-mm-w8a8-kernels.h, htp/matmul-hmx-w8a8.c, htp/matmul-ops.h}` (commit `dad4409c0`) |
| c89 夜間追記 | `iq2s-device-test/continuations/c89/phase89-report.md` (commit `010c7e629`) |
| 本報告書 | `iq2s-device-test/continuations/c90/phase90-report.md` |
| 生ログ | `c89/logs/tbo/perf_*` (新しい run で上書き済み), `c89/logs/night/f1.log` |

ブランチ `codex/c90-tq10-hmx-w8a8` の構成:
- `010c7e629` docs(c89) 夜間追記
- `dad4409c0` hexagon: TQ1_0 HMX w8a8 weight rescale
- 本報告書のコミット (tip)
