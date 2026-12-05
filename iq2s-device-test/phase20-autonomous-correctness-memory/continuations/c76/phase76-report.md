# Phase 76 報告書: IQ2_S / IQ3_XXS / IQ3_S の tiled 実装と splits 指標の失効

作業ブランチ `codex/c76-3types`（上流 `7f6ead10de` 基準）。
fork 標準 4 lib とメイン worktree は不変。

## 結論

1. **IQ2_S と IQ3_XXS は上流 2.0 流儀で実装し、実機で正しさを確認した**（恒等行列 probe 全 8192 要素一致、test-backend-ops 全行 PASS）。
2. **IQ3_S は実装したが、1 行あたり 1 要素（k=0）が一致せず、このフェーズでは無効化した**。原因は未特定。
3. **最重要: splits 262 -> 246 は IQ2_XS の効果ではなく、run 順（端末の暖まり方）の artifact だった**。同一バイナリが 246 と 262 の両方を出す。Phase 75 の中心数値と issue #33828 の記述は訂正が必要。
4. ビルドは §9.1 レシピで通り、上流 CPU の sdot は 1,120 で期待値一致、rebase に CMake 側の障害はなかった。
5. **IQ2_S と IQ3_XXS を同時に有効化すると 27B が DSP で abort する**（`dspqueue_read failed: 0x2e`）。
   単独なら両方とも完走する（splits 246 / 197）。2 型ぶんの VTCM 要求の合算が原因と見ており、
   本ブランチでは既定で 2 型とも無効にしてある。

---

## §1 rebase とビルド

- 上流 HEAD: `7f6ead10de4fdc3ddd5028db4de6d1dd3d8694b2`（2026-12-06 01:08:19 +0800、Phase 75b と同一）
- `git diff a105b1924..7f6ead10de -- ggml/src/ggml-hexagon` は **0 行**。`codex/c75-iq2xs-spike` の 5 コミットを衝突なしで rebase できた。
- worktree は `llama.cpp-c76`、ブランチ `codex/c76-3types`。
- ビルド 3 ターゲット（ggml-cpu / ggml-hexagon / htp-v81）`BUILD_EXIT=0`。
- dotprod ガード: `GGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm`、`sdot` **1,120**（上流期待値）、`GUARD PASS`。
- 出力 lib の sha256 先頭: base `8c9a712f`、cpu `a538bc11`、hexagon（IQ2_S/IQ3_XXS 有効版）`681c1162`、skel `9f83ac94`。

rebase 後の回帰（実機、`libs/up76`）:

| 対象 | 結果 |
| --- | --- |
| test-backend-ops `iq2_xs` | 53 cases、**0 fail** |
| test-backend-ops `iq2_xxs` | 124 cases、**0 fail** |
| 27B 1 パス | `graph: nodes = 3848, splits = 262` |

---

## §2 splits 指標の失効（Phase 75 の中心数値の訂正）

### 観測

同一の lib セットを 2 回続けて実行すると、splits が変わる。

| run | lib セット | 実行順 | splits | HTP model buffer | CPU に落ちた tensor |
| --- | --- | --- | --- | --- | --- |
| 20261206-005334 | up75（IQ2_XS） | その夜の 2 回目 | **246** | 1765.58 MiB | 462 |
| 20261206-025531 | up76（IQ2_XS rebase） | その夜の 1 回目 | **262** | 1307.42 MiB | 488 |
| 20261206-035008 | up75（同じもの） | 連続 2 回の 1 回目 | **262** | - | - |
| 20261206-035140 | up76（同じもの） | 連続 2 回の 2 回目 | **246** | - | - |

up75 と up76 は hexagon コードが同一（上流差分 0 行）。それでも 246 と 262 の両方が出る。
差は「そのセッションの 1 回目か 2 回目か」と一致する。

### 読み方

- 差は 26 tensor・458 MiB ぶんの重みが HTP に載るかどうか。載る型は IQ2_XS ではなく、
  **既に上流が対応している型**（IQ2_XXS / Q2_K 等）。つまり IQ2_XS の有無とは無関係。
- Phase 75 は base（1 回目、262）→ spike（2 回目、246）の順で測っていた。
  **262 -> 246 は追加した型の効果ではなく、2 回目だったことの効果**と考えるのが自然。
- したがって「IQ2_XS で splits が 16 減る」という主張は取り下げる。
  同様に、issue #33828 の "The graph splits drop from 262 to 246 with just that one type" も訂正対象。

### 以後の扱い

- splits を比較するときは **同一セッションで暖機 1 回 + 本番 1 回**の順で取る（本報告 §7 はその方式）。
- より直接的な指標として、load ログの `cannot be used with preferred buffer type ... (and N others)` と
  `HTP0:0 model buffer size` を併記する。こちらは何が載ったかを直接示す。

---

## §3 IQ2_S

### タイル（328 B、`HTP_TENSOR_TILE_SIZE_IQ2_S`）

`block_iq2_s` は 82 B / 256 要素。32 行 x 32 k のタイルは 328 B で、**元と同じ 0.320 B/要素**（膨張なし）。

| 範囲 | 内容 |
| --- | --- |
| 0..127 | 行 r の 4 グループの sign バイト（各 8 bit、要素ごとに 1 bit） |
| 128..255 | 行 r の 4 グループの grid index 下位 8 bit |
| 256..263 | 4 つの FP16 d（super-block 内のタイル j が行 4j..4j+3 を担当） |
| 264..295 | `scales[kt]`（下位ニブル k 0..15、上位ニブル k 16..31） |
| 296..327 | `qh[kt]`（index l の上位 2 bit が bit 2l..2l+1） |

- grid は 1024 エントリ。VTCM 表は nibble 表 128 B + 2 B コード 2048 B を 8 コピー（skew 4）。
- カーネルは IQ2_XS と同じ 2 回の halfword gather + `vlut16` 展開。index の上位 2 bit は
  `iq_row_word()`（1 B/行 -> word レーン）で取り出し、2*index の bit 9,10 に足す。
- スケールは IQ2_XS と同じ `(2 * scale + 1)` と `d / 8`。

### 工数

IQ2_XS を 1.0 とした実感で **0.7**。見積り 0.6-0.8 の範囲内。
差分は 15 ファイル、実装本体は約 330 行（生成スクリプト約 40 行を含む）。

### 見つけた不具合（2 件）

1. **repack の領域順が逆**（初回）。カーネルは sign を offset 0、index を 128 から読む設計にしたが、
   repack は逆に書いていた。均一データでは両方 0 なので probe が通ってしまい、
   ばらつきデータで 6102/8192 不一致になって判明。修正後 0/8192。
2. **`GGML_TYPE_IQ2_S` は 18 ではなく 22**（上流 enum）。`HTP_TYPE_IQ2_S` を 22 に直した。
   併せて `htp_is_tiled_weight_type()` への追加漏れで tbo が全行 "not supported" になっていた。

### 検証

| 項目 | 結果 |
| --- | --- |
| 恒等行列 probe（32x256、全 8192 要素） | 均一 **0/8192**、ばらつき **0/8192** |
| test-backend-ops `iq2_s`（m=64, n=1/2/16/64, k=256） | 53 cases、**0 fail** |
| 既存型の回帰 `iq2_xs` / `iq2_xxs` | 0 fail |

---

## §4 IQ3_XXS

### タイル（392 B、`HTP_TENSOR_TILE_SIZE_IQ3_XXS`）

`block_iq3_xxs` は 98 B / 256 要素。タイルは 392 B で **0.383 B/要素**（元と同じ、膨張なし）。

| 範囲 | 内容 |
| --- | --- |
| 0..255 | 8 面 x 32 B。`tile[32*j + r]` が行 r の grid エントリ j の index |
| 256..383 | 行 r の `scales_and_signs[4*kt..4*kt+3]`（bit 28..31 がスケール、7 bit x 4 が sign index） |
| 384..391 | 4 つの FP16 d |

- grid は 256 エントリ x 4 バイト。**word gather** で 1 エントリ 4 要素を直接取る（`Q6_vgather_ARMVw`）。
  1 タイルあたり 8 回の gather、スクラッチ 1 KB。
- sign は IQ2_XXS と同じ「7 bit + 偶数パリティ」を `Q6_Vh_vpopcount_Vh` で展開。
- スケールは `d / 4 * (2 * scale + 1)`（IQ3_XXS の `db = d * (0.5 + s) * 0.5` と同値）。

### 工数

IQ2_XS = 1.0 として **1.1**。見積り 1.0-1.2 の範囲内。
word gather の再利用で、IQ2_S ほど新規の部品は要らなかった。

### 検証

| 項目 | 結果 |
| --- | --- |
| 恒等行列 probe（32x256、全 8192 要素） | 均一 **0/8192**、ばらつき **0/8192** |
| test-backend-ops `iq3_xxs` | 53 cases、**0 fail** |

---

## §5 IQ3_S（実装したが無効化）

### タイル（456 B、`HTP_TENSOR_TILE_SIZE_IQ3_S`）

`block_iq3_s` は 110 B / 256 要素。タイルは 456 B（理想 440 B、スケールを 1 B/行で持つため +3.6%）。

| 範囲 | 内容 |
| --- | --- |
| 0..255 | 8 面 x 32 B の index 下位 8 bit |
| 256..383 | 行 r の sign 4 バイト（8 要素グループごとに 1 バイト） |
| 384..391 | 4 つの FP16 d |
| 392..423 | `qh[kt]`。bit j がエントリ j の 9 bit 目 |
| 424..455 | 32 k ぶんの 4 bit スケール（下位ニブル） |

### 現状

- 恒等行列 probe: 均一・ばらつきとも **32/8192 不一致**。内訳は **全 32 行の k=0 だけ**。
  均一（全 index 0、sign 0、scale 0）でも 0 になるので、データ依存ではない。
- test-backend-ops `iq3_s` は 54 fail（1 要素の不一致で全ケースが落ちる）。
- 一度目の実装では d スライスを offset 448 に置いており、`hvx_vmem` の 128 B アラインメント
  制約に反して全要素が壊れていた。384 に移して 32/8192 まで減った（この修正は有効）。
- 残る 1 要素は、8 回の word gather の 1 ワード目先頭バイト、またはその消費側にあると見ているが、
  IQ3_XXS と同じ構造で同じ入力（均一）でも差が出るため、VTCM LUT の大きさ（IQ3_S 16,640 B、
  IQ3_XXS 8,352 B）か、9 bit index の bit 10 の扱いを疑っている。**推測で閉じず、無効化して残した。**

無効化の方法: `htp_is_tiled_weight_type()` と `htp-kparams.cpp` の型リストから `GGML_TYPE_IQ3_S` を外した。
コードとテーブルは残してあるので、次フェーズで直せば 2 行の追加で有効化できる。

---

## §6 MUL_MAT_ID（MoE）経路

27B の load ログで、HTP に載らなかった tensor の数は 488（IQ2_XS のみの時点）。
4 型すべてを載せても、この数は主に **expert 側の `MUL_MAT_ID`** と、メモリ状況で決まる。

- `MUL_MAT_ID` は `supports_op` で HTP に受理されるが、expert 重みは tensor 単位で
  CPU に落ちるものがある（§2 の 26 tensor の増減がその証拠）。
- 型対応を増やしても splits が期待どおり減らない主因はここで、**型の追加だけでは閉じない**。
- tiled な `MUL_MAT_ID` 対応は次フェーズ以降の候補（本フェーズでは実装しない）。

---

## §7 測定（27B、NGL 44、128 prompt tokens、4 forwards）

同一セッションで「暖機 1 回 -> 本番 1 回 -> CPU のみ 1 回」の順に実行。
lib は `libs/up76`（IQ2_S + IQ3_XXS 有効）、標準セットは前後で検証・復元。

### 結果

| run | 構成 | 実行順 | exit | splits | prefill 128 tok | decode 4 fwd | tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20261206-052548 | IQ2_S + IQ3_XXS 有効 | 本番 | **134 (abort)** | 73 | - | - | 0 |
| 20261206-053527 | IQ3_XXS のみ | 単独 | 0 | **197** | 61,070 ms | 5,346 ms | 4 |
| 20261206-053900 | IQ2_S のみ | 単独 | 0 | **246** | 53,721 ms | 2,119 ms | 4 |
| 20261206-052627 | ngl 0（CPU 参照） | - | 0 | 1 | 54,665 ms | 906 ms | 4 |

- **2 型を同時に有効化すると 27B が DSP 側で abort する**:
  `ggml-hex: dspqueue_read failed: 0x0000002e` -> `ggml_abort`（`flush_pending`）。
  単独では両方とも完走するので、原因は型ごとのコードではなく **2 型ぶんの VTCM 要求の合算**
  （IQ2_S の LUT 9,344 B + IQ3_XXS の LUT 8,352 B + 2 型ぶんのタイルステージング）と見ている。
  ここは推測で閉じず、次フェーズの最優先項目にする。
- IQ3_XXS 単独の splits 197 は、暖機後の 246 より 49 少ない。型を足すこと自体は分割を減らす方向に
  働くが、同時に載せるとリソースで落ちる、というのが今の実測。
- 速度は run 間のばらつき（同じ build で prefill 53.7 s / 61.1 s）と swap（311k-766k pages、
  1 GB 上限超）のため比較に使わない。**速度の主張はしない。**
- argmax: CPU 参照 run（ngl 0）の TOKEN id は `3404 / 3655 / ...` で、Phase 75 の 4 値
  （3404 / 3655 / 364 / 11）と一致した。IQ2_S 単独・IQ3_XXS 単独の run は rc 0・4 forwards で
  完走したが、**この 2 本は TOKEN id をログに残していない**（grep の head で切った）。
  次の測定では `P75E_OUT` を必ず保存する。

### 既定の有効化状態（本ブランチ）

2 型同時の abort を踏まえ、`codex/c76-3types` では **IQ2_S と IQ3_XXS を有効化リストから外した**
（コードとテーブルは残す）。既定で安全な状態にしておき、VTCM の合算を直した時点で 2 行戻せば有効になる。
IQ2_XS は Phase 75 と同じく有効。


---

## §8 PR ブランチ

`hexagon-iq2-tiled`（上流 `7f6ead10de` から新規）。fork 専用物は入れない。

PR ブランチは今フェーズでは作らない。理由:

1. 2 型を同時に有効化すると 27B が abort する（§7）。型ごとの PR は単独なら通るが、
   両方入った状態を review に出せない。
2. fork 専用資産（`iq2s-device-test/` 配下）を除いた PR 用ツリーを作るには、型ごとの
   コミット分割が要る。分割方針は決めてある（下記）が、abort の修正後にまとめて作るほうが安全。

分割方針（次フェーズ）:

1. `hexagon-iq2-tiled` を上流 HEAD から作る。
2. IQ2_XS（Phase 75 の 2 コミットを 1 つに squash、fork 専用資産を除く）
3. IQ2_S（本ブランチの IQ2_S 差分 + 共通ヘルパーの整理）
4. IQ3_XXS（word gather と grid 表）
5. IQ3_S（1 要素/行の不一致を直してから）

各コミットメッセージは `ggml-hexagon: add IQ2_S tiled matmul` の形 + `Assisted-by: Mistral Vibe`。


---

## §9 issue #33828 への追記草案（英語、投稿は所有者承認後）

> Correction on the graph split count.
>
> The 262 -> 246 figure in the original post does not reproduce. With the same binaries,
> the same model and the same n-gpu-layers, the 27B model reports 262 splits on a cold
> device and 246 when a previous run has already warmed it up. The load log shows the
> difference is 26 weight tensors (458 MiB) that land in the HTP buffer in the warm case;
> none of them are the IQ2 type under test. The split count therefore tracks device state,
> not the set of tiled types. Both numbers are from a single measured run each, so I
> withdraw the claim that adding one IQ2 type reduces the split count by 16.
>
> What does hold: test-backend-ops covers the new types, and the identity-matrix probe
> matches the CPU reference element for element.

---

## §10 次フェーズ

1. IQ3_S の残る 1 要素/行を直す（切り分けは §5 のとおり）。
2. splits ではなく **load ログの HTP バッファ量と CPU tensor 数**を主指標にして型の効果を測る。
3. 4 型が載った状態で速度 A/B（冷機・cap 一致・3 反復）。今夜の swap は 1 GB/run を超えており、
   比較に使える run を取るには常駐アプリを落とす必要がある。
4. `MUL_MAT_ID` の tiled 対応（型対応だけでは閉じない）。
