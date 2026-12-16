# Phase 88 (Upstream Lane): TQ1_0 の tiled 実装 (2-bit 再パック + int8 vrmpyacc)

作業日: 2026-12-16 23:27-00:45 (JST)。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c88` (branch `codex/c88-tq10-tiled`)。
**PC のみ**。実機・adb・npu-gate には触れていない。`hexagon-iq-tiled` (`9f1aa9c5b`)、`codex/c87-loyal-tq10` (`4ce151381`)、`codex/c84-rebase2` は無変更。

## 0. 結論

| 目標 | 判定 | 要点 |
| --- | --- | --- |
| 0 設計の文書化 | PASS | タイル = 32 行 x 256 列、2112 B (2-bit コード 2048 + d 64)。ggml 比 +22.22%。docs に仕様を追記 |
| 1 型の受け入れ | PASS | (a)-(e) すべて実装。(c) `htp_mm_tiled_weight_type` と (e) `get_hvx_act_format` は**変更不要** (既定で Q8_0 を返す) |
| 2 repack | PASS | `htp-repack.cpp` に pack/unpack を追加。コード 3 は assert で排除。out-of-place (IQ3_S と同じ `max(tiled, nbytes)` 経路) |
| 3 HVX カーネル | PASS | `tiled_vec_dot_tq1_0_32x1/32x2`。2-bit 展開は `unpack_q3_k_low2` + `vsub 1` (1 op)。DSP ビルド rc=0 |
| 4 stub 検証 | PASS (数値はホストのみ) | TQ1_0 MUL_MAT 48 件中 41 件 SUPPORTED / 7 件は全 tiled 型共通の batched 拒否。**stub は数値を出さない**ため、ホストに tile model を追加して repack/unpack/d を実測 (§5.3) |
| 5 報告 | PASS | 本報告書。ブランチ sha は §7 |

最重要: **カーネルの速度は実機未測**。stub は計算をせず (出力をゼロ埋め)、DSP ライブラリは x86 で動かない。本 Phase で数値的に検証できたのは「タイルのビット配置・コード割当・d の行対応・unpack の可逆性」までで、HVX イントリンシックの意味論は既存カーネル (Q2_0/Q3_K) との共通部分に依存する。

## 1. 目標0: タイル仕様とメモリ

### 1.1 ブランチ

```
git worktree add -b codex/c88-tq10-tiled .../llama.cpp-c88 4ce151381
```
`4ce151381` = Phase 87 の tip (`ad7cbe906` Loyal パッチ + `docs(c87)`)。

### 1.2 タイル仕様 (確定)

方針 (c) 2-bit 再パック。**タイルは 32 行 x 256 列 (= ggml の 1 ブロック長)**。Phase 87 §4.1 の「32x32 をバイトコピーで切り出せない」制約を、k 方向 256 を 1 単位にすることで回避した。

| 項目 | 値 |
| --- | --- |
| タイル形状 | 32 行 (N) x 256 列 (K) |
| `HTP_TENSOR_TILE_K_TQ1_0` | 256 |
| コード領域 | bytes 0..2047 (16 本の HVX ベクタ = 32 行 x 64 B) |
| アドレス式 | `plane = k / 16`, `byte = row * 4 + (k % 4)`, `field = (k / 4) % 4` |
| コード割当 | 0 = -1, 1 = 0, 2 = +1、3 = 未使用 (repack で assert) |
| d 領域 | bytes 2048..2111 (32 x FP16、`2048 + 2 * row`) |
| `HTP_TENSOR_TILE_SIZE_TQ1_0` | 2112 |
| VTCM 整列後 | 2176 (128 の倍数、+3.0%) |
| `htp_tiled_row_size` | `(ne0 / 256) * 66` (32 行あたり 2112 B を 32 で割った 66 B/列) |
| 活性 | Q8_0 タイル (1152 B/32 k)。1 重みタイル = 8 活性タイル |

コード割当は指示書の例 (0 -> 0, 1 -> +1, 2 -> -1) ではなく **0 -> -1, 1 -> 0, 2 -> +1** にした。この形ならカーネル側の符号化が `vsub(1)` 1 命令で済み、テーブル参照 (vlut) が要らない。値の集合は同じ。

### 1.3 メモリ再試算

| 対象 | 生 (GiB) | tiled (GiB) | 増分 |
| --- | ---: | ---: | ---: |
| TQ1_0 (400 本、5,131,468,800 B) | 4.779 | **5.841** | +1.062 (+22.22%) |
| モデル全体 (6,163,839,520 B) | 5.741 | **6.803** | +1.062 |

指示書の 6.792 GiB とは 0.011 GiB 差。内訳は同じ計算で、丸めの差。VTCM は 1 タイル 2176 B を `n_prefetch` 枚だけ持つ (既存の HVX tiled 経路と同一の見積り式)。

## 2. 目標1: 型の受け入れ

| # | 箇所 | 実施 |
| --- | --- | --- |
| a | `htp/htp-ops.h` | `HTP_TYPE_TQ1_0 = 34` を追加 (GGML_TYPE_TQ1_0 = 34 と一致) |
| b | `ggml-hexagon.cpp` | `static_assert(HTP_TYPE_TQ1_0 == GGML_TYPE_TQ1_0)` を追加 |
| c | `htp-kparams.cpp` `htp_matmul_check_types` | MUL_MAT と MUL_MAT_ID の両 switch に `case GGML_TYPE_TQ1_0` |
| d | `htp-repack.h` | `htp_is_tiled_weight_type` に追加、`htp_tiled_row_size` に case 追加 |
| e | `matmul-ops.h` | **変更なし**。`htp_mm_tiled_weight_type` は TQ1_0 をそのまま返し、`htp_mm_get_hvx_act_format` は `htp_mm_weight_has_offset` に無いので Q8_0 になる (対称ゆえ offset 不要、意図どおり) |

追加の 1 点: `htp-matmul_is_hmx_eligible` の先頭で TQ1_0 を **除外**した。

```c
    // TQ1_0 has no HMX weight path yet, so it runs on the HVX tiled kernels only
    if (wtype == GGML_TYPE_TQ1_0) {
        return false;
    }
```

理由: `htp_matmul_is_hmx_eligible` は「tiled 型なら HMX 可」と判定する。HMX 側には (i) `dequantize_tiled_weight_to_fp16_task_*` (f16 経路、本 Phase のスコープ外) と (ii) `rescale_*_weight_superblock` (w8a8 経路) のどちらも TQ1_0 用が無く、このままでは未知タイルを f16 として読む経路に落ちる。HMX 除外は最小の防波堤で、Phase 89 で f16 経路か w8a8 経路を足すときに一緒に外す。

`htp_mm_hmx_lut_bytes_raw` は指示書どおり**触っていない** (TQ1_0 は LUT 無し = 0)。融合チェックも未変更。

## 3. 目標2: repack

`htp-repack.cpp` に 128 行を追加。

- `repack_tq1_0_tiled()` (raw -> tiled): 既存の `block_tq1_0` を走査し、`tq1_0_digit()` (magic multiply `(byte * 3^n) * 3 >> 8`) で 256 個の trit を出して `tq1_0_store_at()` で 2-bit コードを書く。d は `2048 + 2 * row` にコピー。列タイル単位で 4 スレッド並列 (`repack_parallel_for_ct`)、タイルは `memset` でゼロ化してから OR で詰める。
- `repack_tiled_tq1_0()` (tiled -> raw): 逆変換。`quantize_row_tq1_0_ref` と同じ「先頭 trit が最上位、0..242 を 243 で切り上げ除算して 0..255 に拡大」の式で `qs[]` / `qh[]` を再構成する。
- ディスパッチャ `htp_repack_tensor_tiled` / `htp_unpack_tensor_tiled` に case 追加。
- out-of-place: `htp_tiled_row_size` が ggml より大きいので `ggml_backend_hexagon_buffer_type_get_alloc_size` の `max(tiled, nbytes)` がそのまま効く (IQ3_S と同じ機構)。**in-place ではない**点だけ IQ2_XS と違う。

コード 3 の混入防止は `tq1_0_store_at()` の `GGML_ASSERT(code < 3)`。trit は 0..2 しか作らないので構造的に起きないが、式を書き換えたときに落ちるようにしてある。

## 4. 目標3: HVX カーネル

### 4.1 構造

```
tiled_vec_dot_tq1_0_32x1(n, s, vx = 重みタイル, vy = Q8_0 活性, ...)
  for kt in 0 .. n / 256:                       # 重みタイル (VTCM stride 2176)
    for sub in 0 .. 7:                          # 32 k ごと
      vptr   = tile + 2 * sub * 128             # 2 ベクタ = 32x32 の 2-bit コード
      v_act  = act + (8 * kt + sub) * 1152      # Q8_0 活性タイル
      v_sum  = accum_tq1_0_32x1(vptr, v_act)    # 8 x vrmpyacc
      v_tile_qf += v_sum * d_a                  # 活性スケール
    v_sum_float += v_tile_qf * d_w              # 重みスケール (2048 の FP16 x 32)
  store_row(...)
```

- 重みの展開は `unpack_q3_k_low2(vptr, g, 0x03)` + `vsub 1` (`unpack_tq1_0_group`)。Q3_K/Q2_K と同じ `vrmpy` バイト順をそのまま使う。
- `accum_tq1_0_32x1` は 8 グループ (32 k) を 8 回の `Q6_Vw_vrmpyacc_VwVbVb` で畳む。32x2 も同型。
- d は 1 タイル 1 回だけ f16 -> f32 して掛ける (Q1_0 の 128 k タイルと同じ位置付け)。

### 4.2 演算数の概算 (実測ではない)

vrmpyacc 1 回 = 128 積和。TQ1_0 はその前に「シフト + マスク + 引き算」の 3 ベクタ演算が要る (g = 0 と 4 はシフト省略)。つまり **128 MAC あたり 4 命令**。Q2_0 は 3 命令 + オフセット補正、Q4_0 は 8 vrmpyacc あたり 4 シフト/マスクで約 2 命令/128 MAC。したがって同じ tiled HVX 経路では Q4_0 より 1.3 倍前後遅い見込み。**この数字は Phase 89 の実機で置き換える**。

## 5. 目標4: 検証

### 5.1 DSP (Hexagon) ビルド

SDK 6.6.0.0 + HEXAGON_Tools 19.0.07 で v81 スケルを単体ビルド。

```
cmake -S ggml/src/ggml-hexagon/htp -B build-htp-v81 -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=.../htp/cmake-toolchain.cmake -DCMAKE_BUILD_TYPE=Release \
  -DHEXAGON_SDK_ROOT=C:/Qualcomm/Hexagon_SDK/6.6.0.0 \
  -DHEXAGON_TOOLS_ROOT=C:/Qualcomm/Hexagon_SDK/6.6.0.0/tools/HEXAGON_Tools/19.0.07 \
  -DDSP_VERSION=v81 -DPREBUILT_LIB_DIR=toolv21_v81
```

結果: **46/46 ターゲット、`libggml-htp-v81.so` まで rc=0** (`matmul-hvx.c`, `matmul-hmx-*.c` を含む)。HVX イントリンシックの型・名前はここで検証済み。
注: `PREBUILT_LIB_DIR` を渡さないと SDK の `hexagon_fun.cmake` が `string(FIND` で落ちる (SDK 6.6 の要件)。

### 5.2 stub ビルド + supports-op

clang-cl (LLVM 22.1.8) + Ninja + vcvars64。

```
cmake -B build-stub-ninja -G Ninja -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DLLAMA_CURL=OFF \
  -DGGML_HEXAGON=ON -DGGML_HEXAGON_STUB=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-stub-ninja -j 16 --target test-backend-ops      # rc=0
./build-stub-ninja/bin/test-backend-ops.exe support -b HTP0         # rc=0, "2/2 backends passed"
```

MUL_MAT の型別集計 (`test-backend-ops support -b HTP0 -o MUL_MAT` を ANSI 除去して集計):

| 型 | 件数 | SUPPORTED | NOT SUPPORTED |
| --- | ---: | ---: | ---: |
| **tq1_0** | **48** | **41** | **7** |
| q1_0 | 121 | 64 | 57 |
| q2_0 | 121 | 64 | 57 |
| q4_0 | 159 | 94 | 65 |
| tq2_0 | 48 | 0 | 48 |

- TQ1_0 の 7 件の拒否はすべて `bs=[3,2]` (バッチ付き)。q4_0/q8_0/q1_0/q2_0/iq2_xxs も同じ 7 形状を拒否する **既存の制約** (batched tiled は HMX 専用で、tiled 型は HMX 非対象)。TQ1_0 だけの後退ではない。
- TQ2_0 が 48 件すべて拒否なのに対し TQ1_0 が 41 件通ることで、追加が TQ1_0 に限定されていることを確認した。

生ログ例 (抜粋):

```
MUL_MAT(type_a=tq1_0,type_b=f32,m=48,n=2,k=2560,bs=[1,1],nr=[1,1],...): SUPPORTED
MUL_MAT(type_a=tq1_0,type_b=f32,m=48,n=16,k=2560,bs=[1,1],nr=[1,1],...): SUPPORTED
MUL_MAT(type_a=tq1_0,type_b=f32,m=4100,n=9,k=256,bs=[1,1],nr=[1,1],...): SUPPORTED
MUL_MAT(type_a=tq1_0,type_b=f32,m=64,n=2,k=256,bs=[3,2],nr=[2,1],...): NOT SUPPORTED
MUL_MAT(type_a=tq2_0,type_b=f32,m=48,n=2,k=2560,bs=[1,1],nr=[1,1],...): NOT SUPPORTED
```

### 5.3 ホスト数値検証 (stub の代わり)

stub は「出力テンソルをゼロ埋めするので数値の正しさは意味を持たない」と docs に明記されている (`docs/backend/snapdragon/developer.md` "Host-Side Stub Builds and Tests")。DSP ライブラリも x86 では動かない。そこで **repack と カーネルの添字・d 適用をホストで検証する小さなプログラム**を追加した (`iq2s-device-test/continuations/c88/tq1_0_tile_model.cpp`)。

検証内容:
1. `htp_repack_tensor_tiled()` の出力を、カーネルと同じ順序 (タイル -> 32 k サブタイル -> 4 k グループ -> byte j = k%4) で読み、全要素を `dequantize_row_tq1_0()` と比較。d も行ごとに比較 (行入れ替わり検出のため d を row 依存の値にした)。
2. `htp_unpack_tensor_tiled()` の往復がバイト一致。
3. 上記の読み方で 1 行分の内積を組み立て、`dequantize_row_tq1_0()` の値との内積と比較 (d の適用位置の検証)。

結果 (2 形状、生ログ):

```
== ne0 2048, ne1 64
raw bytes 27648, tiled bytes 33792 (+22.2%)
PASS: every element and every d matches dequantize_row_tq1_0 (131072 elements)
PASS: unpack round trip is byte exact (27648 bytes)
PASS: dot product replay max err 0
== ne0 5120, ne1 128
raw bytes 138240, tiled bytes 168960 (+22.2%)
PASS: every element and every d matches dequantize_row_tq1_0 (655360 elements)
PASS: unpack round trip is byte exact (138240 bytes)
PASS: dot product replay max err 0
ALL PASS
```

`ne0 = 5120` は Loyal 6GB の実際の k。バイト数は 54 -> 66 B / 256 列の +22.2% と一致。

この検証で言えること / 言えないこと:
- 言える: タイルのビット配置、コード割当、d の行対応、unpack の可逆性、k の並び (vrmpy バイト順) が ggml の dequant と一致する。
- 言えない: HVX イントリンシック (`vrmpyacc`, `vsub`, `vlut` 等) の実際の意味論、活性タイル (Q8_0) の並び。これらは既存の Q2_0/Q3_K/Q1_0 カーネルと共通の部分で、実機で検証済みの資産に依存する。

### 5.4 過程で観測したこと (記録)

- clang-cl 22.1.8 /O2 で「48 バイトを 32/16 の 2 グループに分けて再構成する」書き方のとき、unpack の結果が 1 バイトずれた (デバッグ printf を 1 行足すと直る)。ループを 1 本 (`m < 48` で `k0`/`stride` を切り替え) に書き換えたら安定して一致した。ホスト側のみの話で DSP には影響しないが、同じ形を再利用するときは注意。
- `test-backend-ops support` は色付き出力なので、集計は ANSI を除去してから行うこと。

## 6. 目標5: Phase 89 (実機) への申し送り

1. **速度**: 本 Phase は未測。Phase 89 で (i) `test-backend-ops perf -o MUL_MAT -p tq1_0` 相当、(ii) Loyal 6GB の pp/tg を測る。比較対象は Phase 87 の CPU ベースライン (pp512 3.60 t/s、tg128 4 スレッド 1.57 t/s)。
2. **ngl 候補**: 重み 6.803 GiB (tiled) + KV。Phase 84 の IQ2_S 27B は 9.26 GB で ngl 44 が動いているので、まず **ngl 44 前後**から。RAM 実装値の取得 (`adb shell cat /proc/meminfo`、`dumpsys meminfo`) は Phase 89 の npu-gate 手順に含める。
3. **測定プロトコル案**: Phase 80/84 と同じ (3 run ロビン、median、prompt 128 tokens、`GGML_HEXAGON_PROFILE=1` で split 数)。TQ1_0 は 400 テンソルすべてが MUL_MAT なので、splits が「TQ1_0 の matmul 6 本 x 64 層 + 出力ヘッド」に落ちるかを見る。
4. **MUL_MAT_ID は未検証**。check_types は通したが、`test-backend-ops` の MUL_MAT_ID に TQ1_0 を足していない (指示書のスコープ外)。Loyal 6GB は dense なので不要だが、MoE の TQ1_0 を載せるときは必要。
5. **HMX 経路**は未実装 (§2 の除外)。速度が足りない場合の第一候補は w8a8 (`rescale_tq1_0_weight_superblock`)、第二候補が f16 dequant。

## 7. 成果物と状態

| 物 | 場所 |
| --- | --- |
| 実装 (11 files, +297/-2) | `ggml/src/ggml-hexagon/{htp-kparams.cpp, ggml-hexagon.cpp, htp-repack.cpp, htp-repack.h}`、`htp/{htp-ops.h, htp-tensor.h, matmul-internal.h, hvx-mm-kernels-tiled.h, matmul-hvx.c}`、`tests/test-backend-ops.cpp`、`docs/backend/snapdragon/developer.md` |
| ホスト検証 | `iq2s-device-test/continuations/c88/tq1_0_tile_model.cpp` |
| 本報告書 | `iq2s-device-test/continuations/c88/phase88-report.md` |

ブランチ `codex/c88-tq10-tiled`: 機能コミット **`6b5f33c44`** (11 files +297/-2)、その次のコミットが本報告書とホスト検証スクリプト。

## 8. 指示書からの逸脱・質問

1. `matmul-ops.h` は**変更不要**だった (指示書は `htp_mm_tiled_weight_type` と `get_hvx_act_format` の変更を想定していたが、既定値がそのまま Q8_0 を返す)。
2. `htp_matmul_is_hmx_eligible` に TQ1_0 除外を追加した (指示書に無い変更)。理由は §2。
3. コード割当を指示書の例から変えた (0 = -1, 1 = 0, 2 = +1)。理由は §1.2。
4. **未解決の質問**: MUL_MAT_NX 融合で TQ1_0 と別型 (例: Q4_0) を混ぜた場合、`htp_mm_nx_wtypes_compatible` は「活性形式が同じ」なら許すが、`hvx_mm_nx_2d_tiled` が重みごとに `hvx_mm_init_tiled_vec_dot` を呼ぶ実装かどうか未確認。Loyal 6GB は TQ1_0 + Q3_K (出力ヘッド) + Q2_K (埋め込み) で、活性形式が同じ別型と同居しないため実害は無いと考えるが、MoE で TQ1_0 と Q4_0 を混ぜる構成では確認が要る。
