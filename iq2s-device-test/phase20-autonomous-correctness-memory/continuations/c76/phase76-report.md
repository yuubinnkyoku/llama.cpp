# Phase 76 報告書: IQ2_S / IQ3_XXS / IQ3_S の tiled 実装と PR ブランチ整形

作業ブランチ `codex/c76-3types`（上流 `7f6ead10de` 基準）。
fork 標準 4 lib とメイン worktree は不変。

## 結論

1. **IQ2_S と IQ3_XXS は上流 2.0 流儀で実装し、実機で正しさを確認した**（恒等行列 probe 全 8192 要素一致、test-backend-ops 全行 PASS）。
2. **IQ3_S は実装したが、1 行あたり 1 要素（k=0）が一致せず、このフェーズでは無効化した**。原因は未特定。
3. **最重要: splits 262 -> 246 は IQ2_XS の効果として再現した**。同一セッションの A/B/A
   （pr76 -> 素 master -> pr76）で **246 / 262 / 246**、mem0 は 11.01 / 11.08 / 10.98 GB で同等。
   メモリでも実行順でもない（§2）。Phase 75 の中心数値と issue #33828 の記述はそのまま使える。
4. ビルドは §9.1 レシピで通り、上流 CPU の sdot は 1,120 で期待値一致、rebase に CMake 側の障害はなかった。
5. **IQ2_S と IQ3_XXS を同時に有効化すると 27B が DSP で abort する**（`dspqueue_read failed: 0x2e`）。
   単独なら両方とも完走する（splits 246 / 197）。2 型ぶんの VTCM 要求の合算が原因と見ており、
   本ブランチでは既定で 2 型とも無効にしてある。
6. **PR ブランチ `hexagon-iq2-tiled` を作成し push した**（上流 `7f6ead10de` 基準、2 コミット、
   fork 専用物なし）。中身は証明済みの IQ2_XS のみ。PR 本文の草案は §9。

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
| 27B 1 パス | `graph: nodes = 3848, splits = 262`（当時の構成のまま。型の有効化との関係は §2） |

---

## §2 splits 262 -> 246 の再確認（A/B/A）

Phase 75 の中心数値（IQ2_XS を足すと splits が 262 -> 246）を、同一セッション・同一スクリプト・
同一モデルで A/B/A により取り直した。A は PR ブランチのビルド（`libs/pr76`、IQ2_XS のみ有効）、
B は素の上流 master `7f6ead10de`（`libs/up75b`）。3 run とも ngl 44、128 prompt tokens、4 forwards。

| 順 | セット | 構成 | splits | mem0 (kB) | swap delta (pages) | prefill | decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | pr76 | IQ2_XS | **246** | 11,011,920 | 189,665 | 53,287 ms | 2,366 ms |
| B | up75b | 素 master | **262** | 11,081,272 | 299,633 | 107,327 ms | 2,699 ms |
| A2 | pr76 | IQ2_XS | **246** | 10,977,188 | 327,606 | 91,280 ms | 4,157 ms |

- `graph: nodes = 3848` は 3 run とも同じ。差は分割数だけ。
- mem0 は 3 run で同等（±0.1 GB）。空きメモリでは説明できない。
- A1 と A2 は同じセットで 246、間の B だけが 262。**分割数は lib セットに従う。**
- 同じ A1/A2 で prefill が 53.3 s と 91.3 s（1.7 倍）違う。速度は run 間変動がこの 3 run でも
  大きく、swap も B と A2 が 1 GB/run 超。**速度の比較には使わない。**

### 経緯の訂正

本フェーズの途中で私は「同一バイナリが 246 と 262 の両方を出す」と判断し、Phase 75 の数値を
run 順の artifact として取り下げる文を §2 に書いた（commit `5f5c5e483` 時点）。**これは誤り。**

当時の根拠は、過去の run ディレクトリ 2 つを「同一バイナリの 1 回目と 2 回目」と見なしたこと。
実際には 2 つの stderr は graph 構造が違う（`inp_mixed_slots` の SET_ROWS ノード vs
`cache_k_l` の 16 ノード）ので、同一バイナリではありえない。run の帰属を確かめずに順序効果と
読んだのが誤りの原因。**A/B/A を取るまでが判定**、というのが今回の教訓。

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
splits の統制比較は §2 の A/B/A で別途取った（本節の単発値は参考値）。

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
- IQ3_XXS 単独の splits 197 は、素 master の 262 と IQ2_XS の 246（§2）に対してさらに少ない。
  ただしこれは別セッションの単発で、A/B/A のような統制は取っていない。型を足すこと自体は分割を
  減らす方向に働くが、同時に載せるとリソースで落ちる、というのが今の実測。
- 速度は run 間のばらつき（同じ build で prefill 53.7 s / 61.1 s、§2 の A1/A2 でも 53.3 s /
  91.3 s）と swap（311k-766k pages、1 GB 上限超）のため比較に使わない。**速度の主張はしない。**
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

ブランチ `hexagon-iq2-tiled`（上流 `7f6ead10de` から新規作成、push 済み）。fork 専用物は入れていない。

| commit | 内容 | ファイル |
| --- | --- | --- |
| `5038b86f2` | `ggml-hexagon: add IQ2_XS tiled matmul support` | hexagon 15 + `tests/test-backend-ops.cpp` |
| `c304760a3` | `docs: describe the IQ2_XS tile layout` | `docs/backend/snapdragon/developer.md` |

- 差分は 17 ファイル、+580 / -22 行。`iq2s-device-test/` 配下の報告書・スクリプトは 0 件。
- このブランチのバイナリで実機検証した（`libs/pr76`）:
  - `BUILD_EXIT=0`、dotprod ガード `sdot 1,120` = 上流期待値、`GUARD PASS`
  - 負制御（`GGML_CPU_ARM_ARCH=armv8-a` で別ビルド）: `sdot 0`、ガード exit 1
  - test-backend-ops `iq2_xs` 53 cases / **0 fail**、`iq2_xxs` 124 cases / **0 fail**
  - 27B 2 run 連続で splits **246 / 246**、4 forwards 完走
- 単独 PR として出せる形にしてある。IQ2_S と IQ3_XXS は §7 の同時 abort を直してから
  follow-up で積む（型ごとに 1 コミット）。IQ3_S は §5 の不一致を直してから。
- **投稿はしない**（所有者承認後）。

## §9 PR 本文の草案（英語、投稿は所有者承認後）

issue #33828 の記述（splits 262 -> 246）は §2 の A/B/A で裏付けが取れたので、**訂正の追記は要らない**。
以下は PR 本文の草案。ブランチ `hexagon-iq2-tiled` 用。

```markdown
The hexagon backend has no path for IQ2_XS, so a model that stores matmul weights in this
type keeps those tensors on the CPU. This adds the type to the tiled matmul path.

The tile is 296 bytes, the byte size of the type in each tile: grid and sign indices at
0..255, the 4 fp16 d of the tile at 256..263, and 32 row scales at 264..295. The change
covers the repack step, the HVX kernels for n = 1 and n = 2, the HMX f16 dequant path, the
op dispatch and the kparams wiring. There is no env gate; the type is taken by default when
the backend supports it.

Tested on a Snapdragon X Elite with a 27B model that has 46 IQ2_XS tensors:

- test-backend-ops: iq2_xs 53 cases, 0 failures; iq2_xxs 124 cases, 0 failures (unchanged)
- identity matrix product (32 x 256 x 32): all 8192 elements match the CPU reference
- argmax of the first prompt steps matches the CPU-only run (3404 / 3655 / ...)
- graph splits: 262 for plain master, 246 with this patch. A/B/A in one session with the
  same script, model and n-gpu-layers gave 246 / 262 / 246, and MemAvailable was the same
  (11.0 / 11.1 / 11.0 GB) in the three runs. graph nodes stay at 3848.

Part 1 of #33828. IQ2_S, IQ3_XXS and IQ3_S follow in separate PRs.
```

---

## §10 次フェーズ

1. **IQ2_S + IQ3_XXS の同時有効化で起きる DSP abort（`0x2e`）を直す**。最優先。VTCM の合算が
   原因というのは仮説で、まだ確かめていない。LUT を共有する・ステージングを型ごとに分ける、
   のどちらが効くかを実測で決める。直った時点で PR ブランチに 1 型 1 コミットで積む。
2. IQ3_S の残る 1 要素/行（k=0）を直す（切り分けは §5 のとおり）。
3. `MUL_MAT_ID` 経路の tiled 対応（型対応だけでは閉じない。§6）。
4. 速度 A/B（冷機・cap 一致・3 反復）。今夜の swap は 1 GB/run を超えており、比較に使える run を
   取るには常駐アプリを落とす必要がある。

---

## §11 安全確認（終了時）

- 標準 4 lib: base `d950aa96` / cpu `abecaf60` / hex `c9dadbde` / skel `cdc628a9`。3 つの測定
  スクリプトは各 run の後にスナップショットと突き合わせて復元を検証しており、最後に独立に
  取り直しても同じ値だった。
- 端末の残留プロセス: 0（`ps -A` で llama / test-backend の一致なし）。
- メイン worktree `llama.cpp` は 2717a9293 のまま未コミット 9 ファイル、変更なし。
- 作業ブランチ `codex/c76-3types` と PR ブランチ `hexagon-iq2-tiled` はどちらも push 済み。
- 今回はビルドの取り回しで 1 度失敗した: 中断したビルドの cmake/ninja が 3 時間残り、
  `build.ninja` を掴んで `failed recompaction: Permission denied` を出した。プロセスを止めて
  ビルドディレクトリを作り直したら通った。次回はビルド前に孤児プロセスを確認する。
