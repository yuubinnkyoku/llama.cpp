# Phase 85（Upstream Lane）: PR 本文の最終検証（投稿前ゲート）

作業日: 2026-12-13 22:06-22:40。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-r84`（branch `codex/c84-rebase2`）。
検証対象: PR ブランチ `hexagon-iq-tiled` = `bcea40de3`（6 コミット、base `6790357d4`、22 files +2067/-29）。本フェーズは PR ブランチに触れていない。

## 0. 結論

- 目標1（本文↔実装）: 照合 36 項目のうち **一致 35、不一致 1**。不一致は「上流 master の融合で id が変わる」段落の**因果説明**。
- 目標2（数値の突合せ）: 本文の数値はすべて生ログ・報告書と一致。tbo は**実機に残っていた生ログ 6 本**を直接確認した（3 型が同じ 46/46 なのは記録誤りではない）。
- 目標3（任意・層別融合計測）: **実施**。素の `6790357d4` で融合した `MUL_MAT_NX` は 5 ノードで**すべて同型**。本ブランチは 21 ノードで**すべて同型**。IQ2_XS+IQ3_XXS の 3 層は素の master では**未サポートで CPU 実行**のため、そもそも融合しない。
- 追加切り分け: 融合を `MUL_MAT_NX` だけに限ると、素の `6790357d4` の logits は**融合 OFF とビット一致**した。誤トークンは **NX 以外の融合クラス**由来で、本文の機序説明は成立しない。
- 判定: **本文 1 段落の差し替えを条件に投稿可**。コード・docs・数値に不一致はない。修正案は §4。適用は所有者判断まで待つ。

## 1. 目標1: 本文↔実装の照合

照合先は、docs コミット `b1e9a5a3a` が触れた `docs/backend/snapdragon/developer.md`、repack（`ggml/src/ggml-hexagon/htp-repack.cpp`）、レイアウト定義（`htp/htp-tensor.h`、`htp/matmul-internal.h`）、カーネル（`htp/hvx-mm-kernels-tiled.h`）。

| # | 本文文言 | 照合先 | 判定 |
| --- | --- | --- | --- |
| 1 | 4 型の tiled matmul、型ごとに 1 コミット | 6b38d1cb2 / 3d60c0f4e / fc86b229d / 01aac93d2 | 一致 |
| 2 | docs コミット 1 本、混合型チェックの修正 1 本 | b1e9a5a3a / bcea40de3（計 6 コミット） | 一致 |
| 3 | base は master 6790357d4、IQ4_XS tiled の上 | `merge-base --is-ancestor 03ab4fa02 6790357d4` が真 | 一致 |
| 4 | Fixes #33828 | issue #33828 は本 4 型の tiled 対応を求める open の feature request | 一致 |
| 5 | most weights stay on the CPU | 型別バイト census（§2.1）: 本 4 型で 62.44%、IQ1_M/IQ1_S を足すと 65.89% | 一致（過大でない） |
| 6 | splits 262 / 247 / 73 / 52 | c84 logs: c84bold 262、c84b 247、c83 A 73、c84a1/a2 52 | 一致 |
| 7 | #33828 は同じ 262 splits の時期に出された | issue 本文 "splits the graph into 262 pieces"（master 7f6ead10） | 一致 |
| 8 | 262 -> 247 は 2 base 間の上流 hexagon 変更 | `a9d9b7e28..6790357d4` の hexagon コミット 10 件、実測 B-old 262 / B 247 | 一致（内訳は未分解） |
| 9 | splits は A/B/A（52 / 247 / 52） | c84 の A1/B/A2 と本フェーズの再測 | 一致 |
| 10 | one tile is 32 rows x 32 k | `repack_kquant_to_tiled_grid` のタイル形状、docs の各行 | 一致 |
| 11 | IQ2_XS: 296 B、256 B qs に 9-bit grid index と 7-bit sign index、32 B scale、8 B d、512 entry | `htp-tensor.h:37`、`htp-repack.cpp:1552-1567`、`matmul-internal.h` の `IQ2XS_SIGN_SHIFT 9` / `IQ2XS_SIGN_MASK 0x7F` / `IQ2XS_IDX_LO_MASK 0x3FE`、`gen-iq2-tables.py:19`（512） | 一致 |
| 12 | IQ2_S: 328 B、128 B sign、128 B index low、8 B d、32 B scale、32 B qh、1024 entry、index は 10 bit で上位 2 bit が qh | `htp-tensor.h:49`、`htp-repack.cpp:1593-1597`、`matmul-internal.h` の "4 grid indices of 10 bits ... low 8 bits ... 2 high bits"、`gen-iq2-tables.py:20`（1024） | 一致 |
| 13 | IQ3_XXS: 392 B、256 B index、128 B sign+scale、8 B d、256 entry、entry の 4 magnitude byte は 1 回の word gather、scale と 4 sign index は 1 row 1 word | `htp-tensor.h:60/63`、`htp-repack.cpp:1636-1646`、`matmul-internal.h` の `iq3xxs_gather_issue`（`Q6_vgather_ARMVw`、offset = index << 2）と `IQ3XXS_AUX_OFF` のコメント | 一致 |
| 14 | IQ3_S: 456 B、256 B index、128 B sign、8 B d、32 B scale、32 B qh、512 entry、index は 9 bit で bit 8 が qh | `htp-tensor.h:61/71`、`htp-repack.cpp:1702-1708`、`matmul-internal.h` の `iq3s_gather_issue`（qh の bit j を << 10）と `IQ3S_QH_OFF` のコメント | 一致 |
| 15 | per-byte layout は docs に記載 | docs コミットが 4 型の領域オフセットを追記 | 一致 |
| 16 | 456 B タイルは 32x32 の重みで ggml 側 440 B | IQ3_S は 256 要素 110 B。32 row x 32 k = 32 * 110 / 8 = 440 | 一致 |
| 17 | よって `htp_tiled_row_size()` に IQ3_S の場合が要る | `htp-repack.h` の IQ3_S 分岐（456/32 B per 32 k） | 一致 |
| 18 | 確保は max(tiled size, ggml bytes) | `ggml-hexagon.cpp:1002` の `std::max(tiled_size, ggml_nbytes(t))` | 一致 |
| 19 | 場合が無いと 456 B タイルごとに 16 B はみ出す | 456 - 440 = 16 | 一致 |
| 20 | env ゲート無し、tile が VTCM に載れば既定経路 | 6 コミットの差分に `getenv` 追加なし、tiled 選択部にも env 参照なし | 一致 |
| 21 | 修正は 3 箇所（`htp_mm_nx_wtypes_compatible`、`htp_fusion_can_stack`、`htp-kparams.cpp`）で raw 比較 | `matmul-ops.h:417`、`htp-fusion.cpp:294`、`htp-fusion.cpp:847`、`htp-kparams.cpp:6453/6478` | 一致 |
| 22 | IQ2_S raw 16672 と IQ3_S raw 16544 はどちらも 18432 に丸まる | 256+8\*(2048+4)=16672、128+8\*(2048+4)=16544、2048 丸めで両方 18432 | 一致 |
| 23 | 5 グリッド型の混合ペアはすべて拒否 | raw は 8512 / 8480 / 16672 / 8352 / 16544 で全部相異 | 一致 |
| 24 | 同型融合は不変 | `htp_mm_nx_wtypes_compatible` の早期 return、probe の同型 7 組が融合 | 一致 |
| 25 | 4 新型を関与させないペアの判定は不変 | 片側 0 の比較は前後とも不一致、0==0 のペアは前後とも一致 | 一致 |
| 26 | 旧比較が誤って通した 4 組の差は raw 32-160 B | IQ2_XXS+IQ2_XS 32、IQ2_XS+IQ3_XXS 128、IQ2_S+IQ3_S 128、IQ2_XXS+IQ3_XXS 160 | 一致 |
| 27 | tile 丸め後の LUT 領域は IQ2_XS/IQ3_XXS 10240、IQ2_S/IQ3_S 18432 | 8480/8352 -> 10240、16672/16544 -> 18432（`HTP_MM_HMX_TILE_SIZE` 2048） | 一致 |
| 28 | LUT 無し型は両側 0 で比較 | `htp_mm_hmx_lut_bytes_raw` の default が 0 | 一致 |
| 29 | 表同一性チェックは残る穴を塞ぐ follow-up になり得る | 実装は型のみ比較（表の中身は見ない） | 一致 |
| 30 | 枝 2 本の logits は同一、4 step の id は CPU 参照と一致 | 本フェーズの再測でも 22.1322269 / 22.5645294 / 25.1362209 / 24.9704018 と 3404/3655/364/11 | 一致 |
| 31 | tbo 6 型の通過数 | 実機の生ログ（§2.2） | 一致 |
| 32 | MUL_MAT_ID の型リストは MUL_MAT と同じ場所 | `htp_matmul_check_types` の 2 つの switch に 4 型あり | 一致 |
| 33 | 27B は dense で ID 経路は未検証 | GGUF に expert 系キーなし、run の `MUL_MAT_ID` 実行 0 件 | 一致 |
| 34 | 恒等 probe 36 組中 34、iq3_s 2 件（max rel 0.05）、rebase 前後で同値 | c84 §4.6 と c82 §3.4 が同一値 | 一致 |
| 35 | 融合行列 15 組、異型グリッドは拒否、同型は融合、ON/OFF 一致（例外 iq4_xs+iq2_xxs） | c84 §4.3 の表と一致 | 一致 |
| 36 | 上流融合の観測段落の**因果説明** | 本フェーズの層別計測で否定（§3） | **不一致** |

## 2. 目標2: 数値の突合せ

### 2.1 型別バイト census（目標1 #5 の根拠）

27B GGUF の先頭 12 MB を `adb exec-out` で取得し、ヘッダと tensor info だけを解析した（`p85_census.py`、851 テンソル。data start 10,994,816 B + data 9,248,516,096 B がファイルサイズ 9,259,510,912 B と一致）。

| 型 | テンソル | バイト | 比率 | 素の master での扱い |
| --- | ---: | ---: | ---: | --- |
| IQ3_XXS | 82 | 1,802,321,920 | 19.49% | CPU（本 PR で HTP） |
| IQ2_S | 62 | 1,775,923,200 | 19.20% | CPU（本 PR で HTP） |
| IQ3_S | 64 | 1,342,668,800 | 14.52% | CPU（本 PR で HTP） |
| IQ2_XXS | 59 | 1,105,674,240 | 11.96% | HTP |
| IQ4_XS | 14 | 884,326,400 | 9.56% | HTP（上流の新規） |
| Q2_K | 41 | 877,363,200 | 9.49% | HTP |
| IQ2_XS | 46 | 853,237,760 | 9.23% | CPU（本 PR で HTP） |
| IQ1_M | 18 | 236,257,280 | 2.55% | CPU |
| Q4_K | 9 | 230,031,360 | 2.49% | HTP |
| IQ1_S | 7 | 82,944,000 | 0.90% | CPU |
| BF16 | 96 | 47,185,920 | 0.51% | 1 次元 norm でタイル対象外 |
| F32 | 353 | 10,582,016 | 0.11% | 同上 |

本 4 型 = **62.44%**。素の master で CPU に残るのは IQ1_M + IQ1_S を足して **65.89%**。本文の "most weights" は実測で裏づけられる。

### 2.2 tbo（実機の生ログ）

Phase 84 が端末に残した `/data/local/tmp/c84/tbo_*.txt`（17:22-17:23）を本フェーズで直接読んだ。

| 型 | 生ログ | 判定 |
| --- | --- | --- |
| iq2_xs | `Backend 1/2: HTP0` -> `46/46 tests passed`、`2/2 backends passed` | 一致 |
| iq2_s | 同上 46/46 | 一致 |
| iq3_xxs | 同上 46/46 | 一致 |
| iq3_s | `52/52 tests passed`、2/2 | 一致 |
| iq2_xxs | `56/56 tests passed`、2/2 | 一致 |
| iq4_xs | `64/64 tests passed`、2/2 | 一致 |

3 型が同じ 46/46 なのは転記誤りではない。iq3_s が 52 なのは #33861 の f32 活性ケースを含むため（Phase 82 §3.3 と同じ理由）。

### 2.3 A/B/A と splits

| run | set | splits | TOKEN id | 出所 |
| --- | --- | ---: | --- | --- |
| CPU | r84 ngl 0 | 1 | 3404/3655/364/11 | c84 §5.1 |
| A1 / A2 | r84 | 52 / 52 | 3404/3655/364/11、logits 同一 | c84 §5.1 |
| B / B2 | u84 | 247 / 247 | 47391/115863/663/73927 | c84 §5.1 |
| B-old | a9d9b7e28 | 262 | 3404/3655/364/11 | c84 §5.1 |
| B-nofusion | u84、融合 OFF | 247 | 3404/3655/364/11 | c84 §5.1 |
| 本フェーズ B'（verbose） | u84、融合 ON | 247 | 47391/115863/663/73927 | c85uNX |
| 本フェーズ A'（verbose） | r84、融合 ON | 52 | 3404/3655/364/11 | c85aNX |

`nodes = 3848` は本フェーズの 2 run でも同じ。

### 2.4 速度（Phase 80）

`codex/c80-speed` の phase80-report.md §5.1/§6 と一致: NGL 44、prompt 128 tokens、4 forwards、3 run/arm のラウンドロビン、プロトコル通過 run の中央値で prefill 87.99 -> 51.50 s（1.71x）、decode 668.3 -> 378.6 ms/token（1.77x）、base `d80eed8d8`、枝は 73 splits。

## 3. 目標3: 層別融合計測

### 3.1 方法

`GGML_HEXAGON_VERBOSE=1` で 27B を 1 run 流し、`execute-op MUL_MAT_NX|...` 行の「重み名」と「型」を取り出した。融合 ON（既定）。u84 と r84 の 2 run。端末側で `MUL_MAT` 系の行だけを切り出して pull した。

### 3.2 素の `6790357d4`（u84）

融合した `MUL_MAT_NX` は **5 ノード、すべて同型**。

| 層 | 重み 2 つ | 型 |
| --- | --- | --- |
| blk.23 | attn_q x attn_k | iq2_xxs + iq2_xxs |
| blk.29 | ffn_gate x ffn_up | q2_K + q2_K |
| blk.32 | ffn_gate x ffn_up | iq2_xxs + iq2_xxs |
| blk.51 | attn_v x attn_k | q4_K + q4_K |
| blk.59 | attn_v x attn_k | iq4_xs + iq4_xs |

- **異型ペアの NX は 0 件**。
- IQ2_XS+IQ3_XXS の 3 層（blk.25 / 26 / 61）は NX に現れない。`supports-op` 行を見ると、これらの `ffn_gate` / `ffn_up` は**すべて `no`**（この 3 層は 4 型が未対応なので CPU 実行）。CPU に落ちた op は HTP の opnode にならないため、融合の対象にすらならない。

### 3.3 本ブランチ（r84）

融合した `MUL_MAT_NX` は **21 ノード、すべて同型**。型別の内訳:

| 型 | ノード数 | 層 |
| --- | ---: | --- |
| iq2_xxs | 2 | blk.23 attn_q x attn_k、blk.32 ffn_gate x ffn_up |
| q2_K | 1 | blk.29 ffn_gate x ffn_up |
| iq2_s | 4 | blk.23 / 37 / 47 の ffn、blk.61 attn_qkv x attn_gate |
| iq2_xs | 3 | blk.29 / 36 attn_qkv x attn_gate、blk.48 ffn |
| q4_K | 1 | blk.51 attn_v x attn_k |
| iq4_xs | 1 | blk.59 attn_v x attn_k |
| iq3_xxs | 8 | blk.24 ffn、blk.43 attn_q x attn_k、blk.52 / 53 / 54 / 56 / 57 / 58 attn_qkv x attn_gate |
| iq3_s | 1 | blk.31 attn_v x attn_k |

異型は 0 件。4 型も同型でならび、tiled 経路の同型融合が実モデルで成立している。

blk.25 / 26 / 61 は `MUL_MAT`（`iq2_xs x f16`、`iq3_xxs x f16`）として**別々に**実行される。生サイズ比較が混合ペアを拒否する挙動が、実モデル上でそのまま観測できた。

### 3.4 追加切り分け（融合クラスの特定）

`GGML_HEXAGON_OPFUSION` は 2 以上でビットマスクになる。u84 で 2 run。

| mask | 内容 | splits | TOKEN id | logits step 0 |
| --- | --- | ---: | --- | --- |
| 16 | `MUL_MAT_NX` のみ | 247 | 3404/3655/364/11 | 22.2310219 |
| 2097134 | NX 以外すべて | 247 | 47391/115863/663/73927 | 20.620182 |

- mask 16 の logits は**融合 OFF（c84bnf）と 4 step すべてビット一致**。つまりこのモデルでは NX 融合は数値的に無害で、**誤トークンの原因ではない**。
- mask 2097134 は融合 ON と同じ誤りを再現した。原因は **NX 以外の融合クラス**（`MUL_MAT_ADD`、`RMS_NORM+MUL`、`GDN/SSM` 系など。verbose の実行内訳では `MUL_MAT+ADD` 184、`RMS_NORM+MUL` 912、`SSM_CONV+CONCAT+CPY+SILU` 208、`MUL_MAT+RMS_NORM+MUL` 120）。

### 3.5 解釈

本文は「IQ2_XS+IQ3_XXS が LUT 0 どうしで互換と判定され、融合して誤る」と書いているが、実測は逆:

1. その 3 層は素の master で HTP に載っていない（CPU 実行）ので、融合しない。
2. 素の master の融合 NX は 5 ノードすべて同型。
3. NX 融合を単独で有効にしても出力は融合 OFF と同一。

したがって「本ブランチの raw 比較がこのペアを拒否するから id が正しい」という因果は成立しない。枝が正しい id を出す理由は、4 型が HTP に載って graph の構成自体が変わるためで、commit 6 の効果は別途（混合ペアを拒否すること自体は §3.3 で実測できている）。

## 4. 不一致の詳細と本文修正案

対象段落（現文）:

> While testing the rebase we also observed, on the same 27B model, that master at 6790357d4 produces token ids that differ from the CPU reference when op fusion is enabled. This is reproducible across runs; the same build with `GGML_HEXAGON_OPFUSION=0`, and master at a9d9b7e28, both match the reference. The model mixes IQ2_XS and IQ3_XXS in the gate/up pairs of 3 layers, and both types report a LUT size of 0 in the current check, so the pair passes as compatible. With this branch the raw sizes (8480 vs 8352 B) reject the pair, and the token ids match the CPU reference with fusion enabled.

修正案（観測は残し、機序の断定を実測に置き換える）:

> While testing the rebase we also observed, on the same 27B model, that master at 6790357d4 produces token ids that differ from the CPU reference when op fusion is enabled. This is reproducible across runs; the same build with `GGML_HEXAGON_OPFUSION=0`, and master at a9d9b7e28, both match the reference. The difference is not in the mixed-type fusion: on that build the three layers that pair IQ2_XS with IQ3_XXS are not supported at all, so they stay on the CPU, and every fused MUL_MAT_NX node in the run is a same-type pair. Restricting fusion to MUL_MAT_NX reproduces the fusion-off logits exactly, so another fusion path is involved. The cause is not identified and is outside this change. With this branch those three layers run on the HTP as two separate MUL_MATs (the raw sizes reject the pair) and the token ids match the CPU reference with fusion enabled.

理由: 現文の 3 文（"The model mixes ... so the pair passes as compatible" と "With this branch ... reject the pair"）は、レビュアが 1 run の verbose 出力で反証できる。実測に置き換えれば、むしろ「本ブランチは混合ペアを実モデルで拒否している」という主張の裏づけになる。

## 5. Phase 84 報告書の該当記述

`c84/phase84-report.md` §5.2 は「IQ2_XS+IQ3_XXS が融合可と判定され、2 番目の重みが誤った配置で読まれる」をコード読解からの推定として書いている（同節の補足で「層ごとの融合回数は未実測」と断ってある）。本フェーズの実測でこの推定は否定された。§5.2 の末尾と §0 に短い訂正を入れた（履歴は消さない）。

## 6. やっていないこと / 確定していないこと

- 修正前 5 コミット（`b1e9a5a3a`）の 27B 比較はしていない。§3.5 のとおり 27B に混合 NX ペアは存在しないので、commit 6 が 27B の id を変える見込みは薄いが、**未測**。
- 素の master が誤る融合クラスの特定（どの fusion か）はしていない。NX 以外のどこかまで絞っただけ。
- 恒等 probe の生ログは端末に残っていない（Phase 84 の P4 はファイル保存していない）。§1 #34 は Phase 82 と Phase 84 の 2 報告書の一致で確認した。
- 融合行列 15 組も同じく Phase 84 報告書の記録で照合した（生ログは残っていない）。
- PR 本文の修正適用、PR ブランチの amend、投稿はしていない（指示どおり所有者判断）。

## 7. ゲート記録

`--project 27b`、`--min-mem` なし。`GATE_LOST` (74) は 0 件、`SESSION_EXIT=0`。

| session | 取得 | 解放 | pid | 内容 |
| --- | --- | --- | --- | --- |
| 1 | 22:13:43 | 22:20:52 | 4375 | tbo 生ログ、GGUF ヘッダ、u84 verbose、r84 verbose |
| 2 | 22:21:13 | 22:33:19 | 5762 | 融合 mask 16 / 2097134 |

最終 status:

```
== NPU gate status 2026-12-13 22:33:19 ==
lock:   HELD project=27b pid=5762 since=2026-12-13 22:21:13 age=0s src=heartbeat
token:  27b pid=5762 at=2026-12-13 22:21:13
mem:    MemAvailable=10 GB (10901796 kB)
```

上の status はセッション内で最後に取ったもので、終了時に解放済み。本報告書の作成時点（22:35）は `lock: free`、`mem: MemAvailable=9 GB (10189104 kB)`。

端末の健全性: stock 4 lib（d950aa96 / abecaf60 / c9dadbde / cdc628a9）は 2 セッションの前後で不変。モデルは sha `16c98021...` と 9,259,510,912 B を各 run でピン留め。`guard stopped=0 read_error=0` が 4 run すべて、logcat の adsprpc / fastrpc / subsys / dsp 行は 0 件、残置プロセス 0。

## 8. 資産

- `p85_session.sh`: 1 セッション目（tbo 生ログ、ヘッダ、層別計測 2 run）。
- `p85_fuse.sh`: 2 セッション目（融合 mask 2 run）。
- `p85_census.py`: GGUF ヘッダから型別バイトを集計。
- `logs/`: evid log、pull した run の stderr/stdout/exit、切り出した `execute-op` / `supports-op` 行、`model_header.bin`、`census.txt`。`.gitignore` 対象。

### 8.1 実行の実測値

| tag | set | mask | splits | prefill ms | decode ms |
| --- | --- | ---: | ---: | ---: | ---: |
| c85uNX | up84b | 既定（全 ON） | 247 | 123,789 | 9,681 |
| c85aNX | up84a | 既定（全 ON） | 52 | 80,822 | 5,571 |
| c85nx16 | up84b | 16 | 247 | 209,144 | 13,889 |
| c85nxno | up84b | 2097134 | 247 | 218,563 | 19,327 |
