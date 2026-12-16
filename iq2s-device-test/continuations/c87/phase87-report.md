# Phase 87 (Upstream Lane): Loyal 6GB (TQ1_0) の Hexagon 対応・第一次調査

作業日: 2026-12-16 18:54-20:20 (JST)。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c87` (branch `codex/c87-loyal-tq10`)。
**PC のみ**。実機・adb・npu-gate には触れていない。`hexagon-iq-tiled` (`9f1aa9c5b`) と `codex/c84-rebase2` は無変更。

## 0. 結論

| 目標 | 判定 | 要点 |
| --- | --- | --- |
| 0 前提確認・DL | PASS | base 関係を記録。モデル 6,163,839,520 B、sha256 一致。パッチ `git apply --check` rc=0 |
| 1 パッチ適用 + CPU 動作 | PASS | 1 コミット `ad7cbe906` (9 files +199/-7、コンフリクト 0)。CPU ビルド rc=0。生成確認。ベースライン取得 |
| 2 実装調査 | PASS | TQ1_0 は `htp_matmul_check_types` の default で拒否。**実行時にも全 400 テンソルの MUL_MAT が no** (stub 監査) |
| 3 tiled 設計要件 | PASS (提案) | **32x32 タイルは TQ1_0 では成立しない** (5 trit/byte のパッキングが k 方向 32 おきに絡む)。設計単位は 32x256 スラブか 2-bit 再パック |
| 4 報告 | PASS | 本報告書。最終 sha は §6 |

最重要の新発見 (Phase 88 の設計を変える): **TQ1_0 の 54 B ブロックは「k 方向 256 要素」を 5 trit/byte で詰めており、32x32 タイル (k=32) をバイトコピーで切り出せない**。IQ2/IQ3 と同じ「32x32 タイル + in-place repack」の枠組みはそのままでは使えない (§4.1)。

## 1. 目標0: 前提確認と資材

### 1.1 ブランチと base

- `git worktree add -b codex/c87-loyal-tq10 .../llama.cpp-c87 6790357d4`
- パッチ base `1f1e6cb26a` (2026-12-01 00:50 +0100、`unicode : fix \p{Lu} and \p{Ll} (#33403)`) は **`6790357d4` の祖先**。`git merge-base` = `1f1e6cb26a`、`git rev-list --left-right --count 1f1e6cb26a...6790357d4` = `0 349` (fork base が 349 コミット先行)。

### 1.2 モデルと付属物

DL 先 `D:/models/loyal-6gb` (D: 空き 896 GB を確認後)。

| 物 | サイズ | sha256 | 判定 |
| --- | ---: | --- | --- |
| `loyal-6gb.gguf` | 6,163,839,520 B | `fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079` | HF の `SHA256SUMS` と一致 |
| `runtime/llama-cpp-explicit-post.patch` | 16,336 B | `ca5c760cb0879a83279f9d0675892b1b8b9e0f7b62a736bb960a87f8784c39b6` | 指示書の 16,344 B と 8 B 差 (改行/更新)。中身は同じ構造 |
| `runtime/llama-cpp-base-commit.txt` | 41 B | - | `1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c` |

README の記載: 26.90B パラメータ、TQ1_0 デコーダ 5.13 GB、出力ヘッド Q3_K 0.55 GB、埋め込み Q2_K 0.42 GB、262K context、Apache 2.0。

### 1.3 パッチの適用可否

```
$ git apply --check runtime/llama-cpp-explicit-post.patch ; echo rc=$?
rc=0
```

hunk は複数オフセット (`convert.cu` +32 行、`ggml-cuda.cu` +8/+39 行、`llama-graph.cpp` +50 行、`llama-model.cpp` +30 行、`mmvq.cu` +6 行、`llama-model.h` +5 行) で適用されるが、**失敗は 0**。3-way は不要だった。

## 2. 目標1: パッチ適用と CPU 動作

### 2.1 適用結果

1 コミット `ad7cbe906 loyal: apply explicit-post runtime patch (base 1f1e6cb26)`。

| ファイル | 行 | 内容 |
| --- | ---: | --- |
| `conversion/base.py` | 6 | `sign_mode` に `explicit-post` を追加 (検証と書き出し) |
| `src/llama-model.h` | 2 | `llama_hadamard` に `bool signs_after` |
| `src/llama-model.cpp` | 5 | `sign_mode == "explicit-post"` を受理し `signs_after` を立てる |
| `src/llama-graph.cpp` | 5 | sign 乗算を Hadamard の**後**へ (`W_f = W*H*D` ゆえ `W*x = W_f*(D*(H*x))`) |
| `src/llama-context.cpp` | 4 | グラフ検証で MUL を 1 段 unwrap |
| `ggml/src/ggml-cuda/*` | 184 | TQ1_0 の dequant + matvec (CUDA ビルドでのみ使用) |

**手で porting した箇所は無い**。パッチは base の 2 週間後にあたる fork base へそのまま入った。

### 2.2 ビルド

```
cmake -B build-cpu -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DLLAMA_CURL=OFF
cmake --build build-cpu --config Release -j 16 --target llama-cli llama-bench llama-server
```

- `configure_rc=0`、`build_rc=0`。MSVC 19.44、CPU は AMD Ryzen 7 5800HS (8 コア/16 スレッド、AVX2)。

### 2.3 生成の確認

```
build-cpu/bin/Release/llama-cli.exe -m D:/models/loyal-6gb/loyal-6gb.gguf -c 2048 -n 48 -t 16 \
  -p 'Write one short sentence about the sea.' -st --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --presence-penalty 1.5 --jinja --reasoning-format deepseek --no-warmup
```

- ロード成功 (`ftype : TQ1_0 - 1.69 bpw ternary`)。`prism.hadamard.*` の読み込みエラー無し、TQ1_0 の読み込みエラー無し。
- 出力 (思考): `[Start thinking]` の後に `We need to respond to user: "Write one short sentence about the sea." Need final just one short sentence. Ensure no extra.` まで生成。テンプレート・思考・トークナイザ・TQ1_0 経路が動くことを確認。
- 注意: この版の `llama-cli` は `-no-cnv` を受け付けない。`-st` (`--single-turn`) を使う。
- 48 トークン上限の途中で打ち切った (速度は下記)。出力は対話 UI が吸うので、ログを取るには `-v` が要る (stub 監査で判明)。

### 2.4 ベースライン (llama-bench、各 1 run)

| threads | test | t/s |
| ---: | --- | ---: |
| 16 | pp16 | 1.77 |
| 16 | tg16 | 0.74 |
| 16 | pp512 | 3.60 |
| 16 | tg32 | 0.66 |
| 4 | pp16 | 2.49 |
| 4 | tg16 | **1.57** |

- tg は **4 スレッドが 16 スレッドの 2.1 倍**。8 物理コア + SMT で帯域律速のため。Phase 88 の比較基準は 4 スレッド側に置くのが妥当。
- pp512 は 3.60 t/s (139 s)。端末 (8 Elite) との比較は Phase 88 以降。

## 3. 目標2: 実装調査

### 3.1 テンソルセンサス

`p87_census.py` (gguf-py) の出力:

| 型 | 本数 | バイト | GiB |
| --- | ---: | ---: | ---: |
| TQ1_0 | 400 | 5,131,468,800 | 4.779 |
| Q3_K | 1 | 546,304,000 | 0.509 |
| Q2_K | 1 | 417,177,600 | 0.389 |
| F16 | 96 | 47,185,920 | 0.044 |
| F32 | 353 | 10,582,016 | 0.010 |
| 合計 | 851 | 6,152,718,336 | 5.730 |

- TQ1_0 の内訳: `ffn_down` 64 (17408x5120)、`ffn_gate` 64 + `ffn_up` 64 (5120x17408)、`attn_qkv` 48、`attn_gate` 48、`ssm_out` 48、`attn_q`/`attn_k`/`attn_v`/`attn_output` 各 16。64 層。
- `Q3_K` = `output.weight`、`Q2_K` = `token_embd.weight`、F16 = `ssm_alpha`/`ssm_beta` 系、F32 = norm 類。

メタデータ (生値):

```
general.architecture              = 'qwen35'
prism.hadamard.version            = 1
prism.hadamard.block_size         = 1024
prism.hadamard.transform          = 'normalized-sylvester-walsh-hadamard'
prism.hadamard.axis               = 'input-last-dimension'
prism.hadamard.sign_mode          = 'explicit-post'
prism.hadamard.weight_names       = 400 entries
prism.hadamard.sign_widths        = [5120, 6144, 17408]
prism.hadamard.sign_values        = 28672 entries (+/-1)
prism.hadamard.gdn_v_grouped      = True
```

- **`rot` テンソルは GGUF に無い**。ロード時に F32 1024x1024 を生成し、重みと同じ buffer type に置く (`src/llama-model.cpp:2437` 付近)。したがって HTP では `GGML_HINT_SRC0_IS_HADAMARD` 付き MUL_MAT として見える。

### 3.2 CPU の TQ1_0 実装 (上流に既存)

| 実装 | 場所 |
| --- | --- |
| dequant | `ggml/src/ggml-quants.c:2444` `dequantize_row_tq1_0` (`pow3[6]`, `q = b * 3^n`, `((uint16_t) q * 3) >> 8` して -1) |
| 汎用 vec_dot | `ggml/src/ggml-cpu/quants.c:520` `ggml_vec_dot_tq1_0_q8_K_generic` (q8_K 活性) |
| x86 | `ggml/src/ggml-cpu/arch/x86/quants.c:1505` (AVX2。`avg_epu8` で 3 倍の上位 2 bit を取る) |
| ARM | `ggml/src/ggml-cpu/arch/arm/quants.c:1630` (NEON、dotprod 有効時は `vdotq_s32`) |
| traits | `ggml/src/ggml-cpu/ggml-cpu.c:410` vec_dot = `ggml_vec_dot_tq1_0_q8_K`, vec_dot_type = `Q8_K` |

ARM/x86 とも **trit を実体化しない**。バイトを 1/3/9/27/81 倍して上位ビットに寄せ、`(3b) >> 7` の値をそのまま活性と積み、最後に活性和で +1 分を補正する。この形は HVX へそのまま移植できる (§4.2 (a))。

### 3.3 Hexagon バックエンドでの TQ1_0 の扱い

コード上の拒否点:

| 場所 | 状態 |
| --- | --- |
| `htp/htp-ops.h` の `htp_data_type` | TQ1_0 (34) が**無い** |
| `htp-kparams.cpp:1282-1397` `htp_matmul_check_types` | MUL_MAT と MUL_MAT_ID の 2 つの switch に TQ1_0 が無く `default: return false` |
| `htp-repack.h` `htp_is_tiled_weight_type` | TQ1_0 が無い - repack されない |
| `ggml-hexagon.cpp` の static_assert 群 | TQ1_0 の対応 assert が無い |

帰結: `ggml_backend_hexagon_device_supports_op` が false を返し、スケジューラはその MUL_MAT を CPU に置く。さらに `-ngl` でその層を HTP に置くと重みは HTP バッファに載り、CPU 実行のたびにコピーが要る (コード上の帰結。実測は Phase 88)。

### 3.4 実行時監査 (stub ビルド)

MSVC の stub ビルドは **不可** (`ggml/src/ggml-hexagon/htp/upscale-ops.h:67` の `struct __attribute__((aligned(128)))` を MSVC が解釈できない)。ClangCL ツールセットは未インストール。**clang-cl + Ninja + vcvars64** で構成し直して成功した。

```
cmake -B build-stub-ninja -G Ninja -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl \
      -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DLLAMA_CURL=OFF -DGGML_HEXAGON=ON -DGGML_HEXAGON_STUB=ON
cmake --build build-stub-ninja -j 16 --target llama-cli      # rc=0
GGML_HEXAGON_MBUF=8192 GGML_HEXAGON_VERBOSE=1 llama-cli -v -m loyal-6gb.gguf \
      --device HTP0 --fit off -ngl 2 -c 64 -n 1 -p hi -st --no-warmup
```

`GGML_HEXAGON_VERBOSE=1` と `-v` の両方が必要 (無いと supports-op 行が出ない)。

`p87_opaudit.py` による集計 (115,991 行の `ggml-hex:` から抽出):

| op | 重み型 | 判定 | 問い合わせ数 | テンソル数 |
| --- | --- | --- | ---: | ---: |
| MUL_MAT | tq1_0 | **no** | 4,794 | **400 (全 TQ1_0)** |
| MUL_MAT | tq1_0 | yes | 6 | 3 (すべて `ne11 = 0` の空バッチ) |
| MUL_MAT | q3_K | yes | 12 | 1 (`output.weight`) |
| MUL_MAT | f16 | yes | 1,152 | 96 |
| MUL_MAT_HADAMARD | f32 | yes | 2,816 | 256 |
| GET_ROWS | q2_K | no | 23 | 1 (`token_embd.weight`) |
| SSM_CONV / GATED_DELTA_NET | f32 | yes | 576 / 528 | 49 / 48 |
| RMS_NORM / ROPE / MUL / ADD / SILU / SIGMOID / SOFTPLUS / SCALE | f32 | yes | 各 352-5,900 | - |

生ログ例:

```
ggml-hex: HTP0 supports-op MUL_MAT|blk.0.attn_qkv.weight x  -> |5120:10240 x 5120:512 -> 10240:512|tq1_0 x f32 -> f32|54:1080 x 4:20480 -> 4:40960|HTP0-HOST x NONE -> NONE|no
ggml-hex: HTP0 supports-op MUL_MAT|output.weight x  -> |5120:248320 x 5120:512 -> 248320:512|q3_K x f32 -> f32|110:2200 x 4:20480 -> 4:993280|HTP0 x NONE -> NONE|yes
ggml-hex: HTP0 supports-op MUL_MAT_HADAMARD|attn_norm-0 (reshaped) -> node_20|...|f32 -> f32|...|yes
```

- **TQ1_0 の 400 テンソルすべてが拒否**された。CPU フォールバックは「一部」ではなく「デコーダの重み全部」。
- 逆に、Hadamard 回転 (MUL_MAT_HADAMARD)、SSM/GDN、attention 系、出力ヘッド (Q3_K) は HTP で受ける。TQ1_0 を足すまでのグラフは「TQ1_0 の 6 matmul ごとに切れる」形になる。
- `token_embd` の GET_ROWS (Q2_K) も no。埋め込み gather も CPU 側 (理由は未特定。Phase 88 の調査項目)。
- stub は計算しないため生成結果は無意味。ここで見たいのは supports-op のみ。

### 3.5 挿入点の対応表

IQ2_XS の型コミット `44607aeb6` (16 files) を基準に、TQ1_0 で何が要るかを整理した。○=必要、-=不要、△=任意。

| # | ファイル | IQ2_XS の追加 | TQ1_0 で必要か | 内容 |
| ---: | --- | ---: | --- | --- |
| 1 | `ggml-hexagon.cpp` | +2 | ○ | `static_assert(HTP_TYPE_TQ1_0 == GGML_TYPE_TQ1_0)` |
| 2 | `htp-kparams.cpp` | +2 | ○ | `htp_matmul_check_types` の 2 switch に `case GGML_TYPE_TQ1_0` |
| 3 | `htp/htp-ops.h` | +1 | ○ | `HTP_TYPE_TQ1_0 = 34` |
| 4 | `htp/htp-tensor.h` | +18 | ○ | tile サイズ (216 or スラブ)、`get_tile_size`、`get_row_size`、`get_tile_k` (256)、`get_tile_padded_size` |
| 5 | `htp/htp-repack.cpp` | +44 | ○ | タイル詰め替え (方式は §4) |
| 6 | `htp/htp-repack.h` | +5 | ○ | `htp_is_tiled_weight_type` 追加と `htp_tiled_row_size` の case |
| 7 | `htp/matmul-ops.h` | +8 | ○ | `htp_mm_tiled_weight_type`、`get_hvx_act_format` (Q8_0/Q8_1)、`lut_bytes_raw` は 0 のまま |
| 8 | `htp/matmul-ops.c` | +29 | **-** | LUT コピー不要 (TQ1_0 はテーブル無し) |
| 9 | `htp/matmul-internal.h` | +109 | ○ | trit 展開ヘルパ (magic multiply か 2-bit unpack)。gather/sign マスクは不要 |
| 10 | `htp/hvx-mm-kernels-tiled.h` | +111 | ○ | `tiled_vec_dot_tq1_0_32x1/32x2` |
| 11 | `htp/hmx-mm-f16-kernels.h` | +57 | △ | `dequantize_tiled_weight_to_fp16_task_tq1_0` (f16 GEMM 経路を使う場合) |
| 12 | `htp/matmul-hvx.c` | +13 | ○ | カーネル dispatch の case |
| 13 | `htp/matmul-hmx-f16.c` | +9 | △ | f16 経路の dispatch と `htp_mm_lut_copy` 呼び出し |
| 14 | `htp/gen-iq2xs-tables.py` + `iq2xs-tables.h` | +98 | **-** | LUT 生成不要 |
| 15 | `tests/test-backend-ops.cpp` | +4 | ○ | tile 整合形状のループに TQ1_0 を追加 |

LUT 系 (8, 14) が丸ごと不要なのが IQ 系との最大の違い。代わりに 9 の trit 展開が新規で、ここが難所になる。

## 4. 目標3: tiled 設計の要件

### 4.1 タイル化の制約 (重要)

`dequantize_row_tq1_0` (ggml-quants.c:2444) を読むと、ブロック内の要素順は次のとおり:

- 要素 `0..159`: `qs[m]` (m = 0..31) の trit `n = r/32`。つまり **1 バイトが 32 おきの 5 要素を同時に持つ**。
- 要素 `160..239`: `qs[32+m]` (m = 0..15) の trit `n = (r-160)/16`。
- 要素 `240..255`: `qh[m]` (m = 0..3) の trit `n = (r-240)/4`。

帰結:

1. **32x32 タイル (k = 32) は連続バイト範囲にならない**。k 0..31 のタイルは `qs[0..31]` の trit 0、k 32..63 のタイルは同じ `qs[0..31]` の trit 1、-と 5 タイルが同じ 32 バイトを共有する。k 160..255 は `qs[32..47]` と `qh[0..3]` が混ざる。
2. したがって IQ2/IQ3 のような「32x32 タイルをバイトコピーで作り、`tile ≤ ggml bytes` なら in-place」という枠組みは**そのままでは成立しない**。タイルを作るには trit の展開 (または 2-bit への再パック) が必須。
3. 自然な単位は **32 行 x 256 k のスラブ = 32 x 54 B = 1,728 B**。1,728 B は 128 B の倍数ではない (13.5 個) ので、VTCM/DMA のアライン要求に合わせるなら 1,792 B に pad するか、VTCM 側でコピーする。

### 4.2 デコード方式の候補

| 案 | レイアウト | 重みメモリ | 総メモリ | 追加コスト | 長所 | 短所 |
| --- | --- | --- | --- | --- | --- | --- |
| (a) ggml 保持 + magic multiply | 32x256 スラブ 1,728 B (pad 1,792 B) | 4.779 GiB (pad で 4.956) | 5.730 -> **5.907 GiB** | +0.18 GiB | 追加メモリほぼ無し。x86/ARM と同じ算法。実績のある式 | HVX で `(3b)>>7` をバイト単位で作る必要 (vshuff/vavg 相当)。1 バイト 5 要素なのでタイル当たりの ALU は重い |
| (b) VTCM LUT (1 バイト -> 5 trit) | ggml 保持 + LUT 2 KB | 4.779 GiB | 5.730 GiB | 0 | メモリ増ゼロ | 256 エントリ x 10 bit。halfword gather で 64 バイト/命令。5 trit の展開に shift/mask が要る。既存 grid LUT ほど素直でない |
| (c) 2-bit 再パック | 32x32 タイル 256 B + d 64 B/スラブ | 5.841 GiB | 6.792 GiB | +1.06 GiB | 既存 32-k パイプラインをそのまま使える。デコードは shift/mask + `vrmpyacc` で最単純 | out-of-place repack (224 -> 264 B/tile)。メモリ +22%。ロード時間も増える |
| 参考: int8 | 32x32 x 1 B | 22.8 GiB | 23.8 GiB | +18 GiB | 最速 | 端末に載らない |

- 指示書の「+22% で +1.1 GB」は (c) の見積りで、実測センサスでは **+1.06 GiB**。
- (a) は「in-place repack 可」だが、1,728 B は 128 B アラインでないため 1,792 B に pad すると +0.18 GiB の out-of-place になる。pad 無しで済ませるには VTCM へ 1,728 B 単位でコピーする経路が要る。
- 推奨: **Phase 88 は (c) で 32x32 の既存枠組みに載せ、速度が足りなければ (a) を試す**。(c) は既存 IQ2/IQ3 のカーネル構造・テスト・融合チェックをそのまま流用でき、実装リスクが最小。(a) はメモリで勝つが、HVX のバイト単位 magic multiply を一から書く必要がある。

### 4.3 f16 GEMM 経路の流用 (指示書 3.3)

`hmx-mm-f16-kernels.h` の `dequantize_tiled_weight_to_fp16_task_*` は、タイルを f16 に展開して VTCM に置き、既存の f16 GEMM に渡す。TQ1_0 版は IQ2_XS 版より**単純**:

- LUT 参照が無い (`iq2xxs_decode_expand` 相当が不要)。
- 符号展開が無い (trit がそのまま -1/0/+1)。
- スケールは d のみ (行ごとの 4-bit scale が無い)。

やることは「32x32 タイルの trit を -d/0/+d の f16 に落とす」だけ。VTCM は 32x32x2 B = 2 KB/tile。int8 経路 (vrmpyacc) に対して HMX の f16 スループットは一般に半分だが、実装は最短。**Phase 88 の最初の実装候補として有力** (速度目標を満たすかは実測)。

### 4.4 融合チェック

TQ1_0 は LUT を持たないので `htp_mm_hmx_lut_bytes_raw` は 0。つまり **LUT 無し型同士の混合融合という既知の残余穴と同じ扱い**になる (例: `iq4_xs + q2_k` は前後とも 0==0 で融合可)。TQ1_0 と Q2_K/Q3_K の混合融合は「許される」側に落ちる。Phase 88 で TQ1_0 を導入するときは、この穴を広げないためにも、LUT の代わりに「タイルレイアウト種別」を比較する改善を一緒に入れるのが望ましい (Phase 85 の follow-up 候補と同じ)。

### 4.5 メモリ試算

| 項目 | 現状 | (a) pad 1,792 | (c) 2-bit |
| --- | ---: | ---: | ---: |
| 重み合計 | 5.730 GiB | 5.907 GiB | 6.792 GiB |
| うち TQ1_0 | 4.779 | 4.956 | 5.841 |
| rot (F32 1024x1024) | 4 MiB | 同 | 同 |
| KV ほか (ctx 2048 実行時) | 約 0.35 GiB (RSS 6.08 GiB - 重み 5.73 GiB) | 同 | 同 |

- 端末の RAM 実装値は**未取得** (Phase 88 で `adb shell cat /proc/meminfo` を取る)。参考として Phase 84 では 9.26 GB の 27B (IQ2_S) が ngl 44 で動いており、TQ1_0 tiled 化後の 5.9-6.8 GiB はそれより小さい。
- VTCM は 8 MB (stub の定義値)。タイルは 0.2-2 KB なので VTCM は制約にならない。制約は常に HBM 帯域。

### 4.6 Hadamard の HTP 負荷

- `GGML_HINT_SRC0_IS_HADAMARD` 付き MUL_MAT は hexagon では `HTP_OP_HADAMARD` に落ち、DSP 側に `hadamard_f32` / `hadamard_f16` (`htp/unary-ops.c:3239`, `:3255`) がある。kparams は rot が F32 であること、出力が F32 であることを要求する (`htp-kparams.cpp:1983-1991`)。
- 実測 (§3.4) でも **MUL_MAT_HADAMARD は 2,816 回すべて yes**。TQ1_0 対応とは独立に、回転は既に HTP で受けられる。
- signal 乗算は通常の `MUL` (f32) で、これも yes。
- よって Phase 88 で TQ1_0 を足しても、回転・sign が新たな阻害要因になる見込みは低い (実測は Phase 88)。

## 5. Phase 88 への申し送り

1. 実装順序の提案:
   1. `htp-ops.h` + `ggml-hexagon.cpp` の型追加、`htp_matmul_check_types` の 2 switch。
   2. `htp-repack` に TQ1_0 の詰め替え (まず (c) の 2-bit、32x32 タイル) と `htp_tiled_row_size`。
   3. `hvx-mm-kernels-tiled.h` に `tiled_vec_dot_tq1_0_32x1/32x2`、`matmul-hvx.c` に dispatch。
   4. `tests/test-backend-ops.cpp` のループに TQ1_0 を追加し、ホストの STUB で identity 検証。
   5. 実機 (npu-gate) で tbo と 27B (Loyal) の splits / TOKEN を測る。
2. 決定が必要な点:
   - タイル方式: (c) 2-bit で開始 (推奨) か、(a) magic multiply か。
   - 活性形式: TQ1_0 は対称なので `HTP_MM_HVX_ACT_Q8_0` (offset 無し) が自然。magic multiply を使うなら活性和が必要で `Q8_1` 側の情報を使う設計になる。
   - int8 経路か f16 GEMM 経路か (§4.3)。
3. 未取得の情報:
   - 端末 RAM 実装値、端末での TQ1_0 速度、`token_embd` GET_ROWS (Q2_K) が no の理由。
   - `prism.hadamard` の `weight_names` 400 件のうち、どの層のどの重みが回転対象かの完全な内訳 (本フェーズは件数と sign_widths のみ確認)。
4. 注意:
   - `-ngl` で TQ1_0 層を HTP に置くと重みコピーが毎回走る。TQ1_0 対応が入るまでは `-ngl` を TQ1_0 層に掛けない運用が必要。
   - stub ビルドは Windows では clang-cl が必須 (MSVC は `__attribute__` で落ちる)。CI は Linux なので影響しないが、記録として残す。

## 6. 成果物と状態

- ブランチ `codex/c87-loyal-tq10` は 2 コミット:
  - `ad7cbe906` loyal: apply explicit-post runtime patch (base 1f1e6cb26)
  - docs(c87): survey TQ1_0 for the Hexagon path (本報告書 + `p87_census.py` + `p87_opaudit.py`)。親は `ad7cbe906`
- ブランチの最終 sha は turn の報告に記載する (この報告書自身が docs コミットに入るため、本文には固定値を書かない)。
- `hexagon-iq-tiled` = `9f1aa9c5b`、`codex/c84-rebase2` = `904368868`、`codex/c86-reorder` = `efbe604ad` は無変更。
- 生成物・ログ: `D:/models/loyal-6gb`、`/tmp/p87_*.log` (揮発)。
