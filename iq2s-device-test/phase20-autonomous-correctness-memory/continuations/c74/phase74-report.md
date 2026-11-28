# Phase 74 - GSQ-RCO Q2_K_XL パスA: 載せ替え・品質PASS・新hash凍結・基準値

## §0 結論

- **品質ゲート PASS**: 64-step で argmax 64/64、NLL 平均差 -0.000135、t = -0.0450（±1 内）、相関 最小 0.99727 / 平均 0.99917、CPU argmax が HTP top10 内 64/64。
- **新 hash 凍結**: replay 4 token **`e7f0d71d04c3d1f7f061e60786ca311714478f0d8d47696103a19e96bc3146cd`**（2 run 一致、first token 182416、logit 27.1040077）。AD の `65dd1c56…` は参照値として併記。
- **prefill 512 は 10.33 t/s（49,579 ms）** で AD（8.26 t/s）より高速。**decode 32-step は 747.3 ms/step** で、想定帯 500〜550 を大きく外れる（**留保**: パスB = Q2_0 MUL_MAT_ID HTP カーネルを Phase 75 最優先に再判定）。
- HTP buffer **3,256.73 MiB**（AD 5,348.86 から **-2,092 MiB**）。gate/up の IQ1 系 33 テンソルが CPU フォールバック（ログで確認）。

## §1 ステップ0（PC 側）

1. **取得・照合**: HF の Q2_K_XL 9,792,516,224 B を取得。SHA-256 = `df264db473adf61660f1968726646a73599e295e882d6a120f675363bd8179e0` で **HF の LFS oid と一致**。
   - `gguf-dump` 相当（gguf-py）で 704 テンソルを allocation ファイルと突合: **missing 0 / extra 0 / 型不一致 0**。型内訳 IQ4_NL=13, Q2_0=11, IQ1_S=5, IQ1_M=2, IQ2_XXS=5, IQ2_XS=3, IQ2_S=8, IQ3_XXS=1, IQ4_XS=45, Q4_K=34, Q5_K=22, Q6_K=13, Q8_0=7, BF16=57, F32=478。
   - **L1 の `ffn_gate_up_exps` 行は存在**（blk.1: IQ1_S）。24 層すべて present（配分ファイル側の欠落は再現せず）。
2. **fork の loop 修正**: `29b52d398`（#32694 Inkling 2 Mini）と `690b87d88`（#32704 loop slots after scale pass）を branch に含むことを確認。#32695 は未マージの別実装 PR（open, draft）で不要。
   - CPU の `ggml_vec_dot_q2_0_q8_0` / `iq1_s` / `iq1_m` が quants.c に存在。PC build（HEAD `4a94abf26`, build 12896）で llama-cli が Q2_K_XL を **ロード・生成できる**ことを実証（CPU 4.9 t/s prompt / 3.1 t/s gen）。
3. **PC 品質簡易比較（PPL、同一テキスト 2 chunk、ctx 256）**: AD-IQ2_XXS **4.6110**、Q2_K_XL **4.4309**。Q2_K_XL が良好（簡易指標）。

## §2 ステップ1（端末、`gate with` 経由）

- **転送**: AD GGUF を削除 → Q2_K_XL を push（6.8 MB/s、1,367 s）。端末側 SHA-256 が HF と一致。`/data` 空き 23 GB。
- **LOAD_ONLY**: load_ms 6,487、**HTP buffer 3,256.73 MiB**。`done_getting_tensors: tensor 'blk.1.ffn_gate_up_exps.weight' (iq1_s) (and 32 others) cannot be used with preferred buffer type HTP0:0, using CPU instead` を確認（gate/up IQ1 系 + Q2_0 down の CPU フォールバック）。
- **品質ゲート（64-step、down CPU 参照 vs default）**: PASS（§0）。HTP 側 swap 0、CPU 側 0.36 GiB で有効。
- **基準値（NUB=32、default=13 IQ4_NL down を HTP）**: prefill 512 **49,579 ms（10.33 t/s、swap 0.72 GiB）**、decode 32 **747.3 ms/step（swap 0.02 GiB）**、split `pp bs=32, nodes 11826, splits 1305/652`、HTP 3,256.73 MiB。
- **参考（down-CPU 配置）**: prefill 512 3.56 t/s、decode 32 643.4 ms/step（HTP 887.48 MiB）。HTP 配置の prefill が大幅に良い。

## §3 判定用データと留保

- 品質は PASS。prefill は AD 比 +25%。**decode 747.3 は想定 500〜550 の外**（AD は 377.6）。原因候補: ①Q2_0 down 11 層の CPU 実行、②gate/up IQ1 系の CPU 実行、③HTP と CPU の毎層同期。**パスB（Q2_0 MUL_MAT_ID HTP カーネル）を Phase 75 最優先候補**とする。
- 測定の注意: 11 GiB 窓が取れず、GSQ の測定は MemAvailable 10.9〜11.1 GB で実施（GSQ の rpcmem は 3.26 GB で AD より小さい）。各 run の swap は 1.5 GiB 以内であることを確認。11 GiB 厳守が必要なら再測定。
- AD 常用（NUB=32 + M タイル、`65dd1c56…`）は不変。GSQ 採用は Vibe の判定待ち（留保付き）。

## §4 成果物

- `c66/gsq_load.sh`・`gsq_hash.sh`・`gsq_quality.sh`・`gsq_baseline.sh`・`gsq_baseline_cpu.sh`・`gsq_quality_window.sh`・`gsq_placement.sh`
- `c66/p62_probe.sh`: `MODEL=` でモデルパスを差し替え可能に（既定は AD）。
- PC: `D:\models\inkling2\gsq\Q2_K_XL.gguf`（SHA 一致）、PPL ログ、`check_tensors.py`。

## §5 追記（23:50）: スレッド数チューニングの初期結果

- 新しい decode-probe（`P44_NTHREADS` = decode/prefill 共通、`P44_NTHREADS_BATCH` = prefill 専用）をビルドして導入（sha `ff34f6c5bf2f…`、旧版は `libs/decode-probe-prev` にバックアップ）。
- 同一セッション近接の比較（GSQ、HTP 配置）:
  | 構成 | decode 32-step | prefill 512 |
  | --- | --- | --- |
  | 6 threads（従来） | 605.0 ms/step（t6b run） | 49,579 ms（10.33 t/s、6 threads のとき） |
  | 8 threads | **318.7 ms/step**（t8 run） | 75,315 ms（6.80 t/s、8 threads のとき） |
  | decode 8 / batch 6 | 792.5 ms/step（後半・高温時） | 138,235 ms（3.70 t/s、swap 1.93 GiB で無効） |
- **8 threads で decode が約 1.9x 高速**（318.7 vs 605.0、ただし実行順が後半で熱の影響あり）。**prefill は 6 threads の方が速い**傾向（10.33 vs 6.80）だが、こちらも熱の影響を受けた測定。
- 8/6 の分割（batch 6）は期待に反して遅く、swap 1.93 GiB で無効。**熱ドリフトが大きく、スレッド構成の確定には同一セッション交互 A/B（冷却後）が必要**。
- replay hash は全構成で **`e7f0d71d…` 不変**（スレッド数は数値に影響しない）。

## §6 追記（23:56）: 現時点の方向性

- GSQ は品質 PASS・prefill 高速・decode は AD より遅い（熱の影響を除いても 747→319 の幅）。**スレッド 8 の decode 優位は再検証価値が高い**。
- 次の最適化候補（私の判断）:
  1. 冷却後の同一セッション交互 A/B で「decode 8 / prefill 6」の最適構成を確定（probe は対応済み）。
  2. パスB: Q2_0 MUL_MAT_ID HTP カーネル（11 層の CPU フォールバックを HTP へ）。DSP 実装が必要。
  3. パスC: Q2_0 11 層の Q4_0/IQ4_NL requant（PC 側、+約 1 GB）で down 全 24 層を HTP 化。
- AD 常用（`65dd1c56…`）は維持。GSQ 採用判断は Vibe。

## §7 追記（00:29）: 交互 A/B でスレッド構成を確定

同一セッション・交互 6 run（GSQ、HTP 配置、decode 32-step、MemAvailable 11.29 GB で開始、全 run swap 0.15 GiB 以内で有効）:

| run | decode/batch threads | decode 32-step | swap |
| --- | --- | --- | --- |
| a1 | 6 / 6 | 402.8 ms/step | 0.15 GiB |
| b1 | 8 / 8 | 273.7 ms/step | 0.07 GiB |
| c1 | 8 / 6 | **262.9 ms/step** | 0.02 GiB |
| c2 | 8 / 6 | **260.6 ms/step** | 0.02 GiB |
| b2 | 8 / 8 | 263.0 ms/step | 0.03 GiB |
| a2 | 6 / 6 | 555.4 ms/step | 0.04 GiB |

- **decode は 8 threads が明確に高速**（262〜268 vs 403〜555、約 1.8x）。8/6 と 8/8 はほぼ同等（decode は n_threads のみ使用のため）。
- 推奨: **P44_NTHREADS=8 / P44_NTHREADS_BATCH=6**（decode 最速、prefill は 6 threads の実績を維持）。
- replay hash は全構成で `e7f0d71d…` 不変。GSQ の decode 基準値を **262 ms/step（3.8 t/s、有効）** に更新（6 threads の 747 は高温時で無効）。
- prefill の batch thread A/B は別途実施中（§8 で追記）。

## §8 追記（00:40）: prefill の batch thread A/B（熱ドリフトで結論は留保）

交互 4 run（GSQ、prefill 512、decode threads 8 固定、MemAvailable 11.04 GB 開始）:

| run | batch threads | prefill 512 | swap |
| --- | --- | --- | --- |
| a1 | 6 | 136,525 ms（3.75 t/s） | 0.90 GiB |
| b1 | 8 | 93,780 ms（5.46 t/s） | 0 GiB |
| b2 | 8 | 84,009 ms（6.09 t/s） | 0.01 GiB |
| a2 | 6 | 88,424 ms（5.79 t/s） | 0.15 GiB |

- 平均では batch 8 がやや良い（5.78 vs 4.77 t/s）が、**最初の run（a1）が高温で遅く、順序の影響が大きい**。Phase 74 の 6 threads 10.33 t/s も含め、熱状態で大きく変動するため **prefill の batch thread は確定できない**。
- 現時点の推奨: **P44_NTHREADS=8（decode）、P44_NTHREADS_BATCH=8**（交互 A/B の平均が上、実装も単純）。冷却後に再測定して確定する。
- decode 8/6 と 8/8 は同等（§7）。replay hash は全構成 `e7f0d71d…` 不変。

## §9 追記（02:30）: パスC（Q4_0 requant）は decode で不採用、GSQ 既定 + 8 threads が最良

### パスC 実装

- `requant_q2_0_to_q4_0.py`（PC）: Q2_0 down 11 層（[1152,2304,128]）を dequant → Q4_0 で再量子化し、GGUF 全体を書き直す（KV コピー + 704 テンソル、`Q2_K_XL_q4down.gguf` **10,843,582,592 B**、SHA `a8b4751a…`）。新 GGUF の検証: 704 テンソル、down は IQ4_NL 13 + Q4_0 11、他は不変。
- PC PPL: 元 GSQ 4.4309 → Q4_0 requant **4.4928**（AD 4.6110 よりは良い）。
- 端末 LOAD_ONLY: **HTP buffer 5,079.23 MiB**（Q4_0 down 11 層が HTP へ。元 GSQ 3,256.73、AD 5,348.86）。IQ1 gate/up の CPU フォールバックは残る。

### 同一セッション A/B（decode 32-step、8 threads、MemAvailable 11.08 GB）

| run | モデル / 配置 | decode | HTP buffer | swap |
| --- | --- | --- | --- | --- |
| a1 | GSQ 元（13 IQ4_NL HTP + 11 Q2_0 CPU） | 273.5 ms | 3,256.73 | 0.19 GiB |
| b1 | Q4_0 requant（24 down HTP） | 356.5 ms | 5,079.23 | 0.59 GiB |
| b2 | Q4_0 requant | 342.7 ms | 5,079.23 | 0.20 GiB |
| a2 | GSQ 元 | **229.6 ms** | 3,256.73 | 0.03 GiB |

- **パスC は decode で悪化**（343〜357 vs 230〜273）。Q4_0 の 4.5 bpw で down 重みの帯域が増え、HTP の per-op オーバーヘッド（層数 24 vs 13）も増えるため。**不採用**。
- **down 層数のスイープ**（override-down-6 vs default）: default 13 層 HTP が最速（223〜228 ms）、down-6 は 234 ms（HTP 3,803.48 MiB）。既定配置がほぼ最適。
- **GSQ 既定 + 8 threads が最良: decode 223〜228 ms/step（4.4〜4.5 t/s）**。6 threads の 403〜555、AD（23 HTP down、6 threads）の 377.6 を大きく上回る。
- パスB（Q2_0 MUL_MAT_ID HTP カーネル）も、この per-op オーバーヘッドの傾向から**効果は限定的**と予想（要検証）。

### 端末の状態

- モデル: GSQ 元（9.79 GB）と Q4_0 requant（10.84 GB）が同居。`/data` 空き 22 GB。
- 追加再起動なし。gate は他プロジェクトと共有。

### 次の最適化（自分で決めた順序）

1. 冷却後の prefill 512 A/B（8 threads / 8-6 batch）で prefill 基準を確定。
2. HTP の per-op オーバーヘッド削減（層あたりの ID op コスト）を調査。これが decode の支配要因なら、HTP 層数の最適化やバッチ化が効く。
3. パスB は 2 の結果次第で判断（オーバーヘッドが支配的な場合は優先度を下げる）。

## §10 追記（02:15）: prefill A/B 再測定と split 分析

### prefill 512 の batch thread A/B（再測定、MemAvailable 11.13 GB）

| run | batch | prefill 512 | swap |
| --- | --- | --- | --- |
| a1 | 6 | **43,504 ms（11.77 t/s）** | 0.42 GiB |
| b1 | 8 | 54,796 ms（9.34 t/s） | 0 GiB |
| b2 | 8 | 99,859 ms（5.13 t/s） | 0 GiB |
| a2 | 6 | 97,470 ms（5.25 t/s） | 0 GiB |

- 後半 2 run は熱で約 2 倍遅くなり、**同一構成でも 2 倍の変動**。熱の影響が少ない前半の比較（a1 11.77 vs b1 9.34）では **batch 6 が優位**。
- 推奨: **decode threads 8 / batch threads 6（8/6）**。prefill は冷却状態で 11.8 t/s、decode は 8 threads で 223〜228 ms/step。

### graph split の比較

| 構成 | tg splits | HTP buffer |
| --- | --- | --- |
| GSQ default（13 HTP down） | 652 | 3,256.73 |
| GSQ down-CPU | 652 | 887.48 |
| Q4_0 requant（24 HTP down） | 652 | 5,079.23 |
| GSQ down-6 override | 663 | 3,803.48 |

- splits は配置によらずほぼ一定（652）。decode 223 ms / 652 split ≈ 0.34 ms/split で、**CPU-HTP のセグメント境界コストが decode の支配要因**である可能性が高い。
- split を減らすには CPU セグメントを減らす（例: 現在 CPU にある F32 3D の mixer 系 MUL_MAT を HTP へ）。これは **Phase 73 で承認済みの F32 3D MUL_MAT 実装**（既定 off フラグ `GGML_HEXAGON_F32_3D_MM`）と一致する。

### 次の実装

- Phase 73 の F32 3D MUL_MAT（+ 余力があれば PAD DMA64）を既定 off フラグで実装し、flag off で GSQ hash `e7f0d71d…` の回帰を確認 → LOAD_ONLY → test-backend-ops → 実モデル、の順で検証する。
- これが split 削減・decode 高速化につながるかを測る（オーバーヘッド支配の検証）。

## §11 追記（02:55）: 部分D（gate/up の HTP 配置）の初期結果

- `override-up-6`（blk.0-5 の gate_up を HTP へ）で GSQ の LOAD_ONLY: **HTP buffer 4,031.29 MiB**（既定 3,256.73 から +774.56 MiB）。**gate/up の HTP 配置は型チェックを通る**（IQ1 系を含む 6 層分が載る）。
- 同一セッション A/B（decode 32-step、8 threads、MemAvailable 10.99 GB）:

| run | 配置 | decode | HTP buffer | splits | swap |
| --- | --- | --- | --- | --- | --- |
| d1 | 既定（gate/up CPU） | 1,012.9 ms（外れ値） | 3,256.73 | 652 | 0 |
| u1 | up-6 | **246.8 ms** | 4,031.29 | 663 | 0.03 GiB |
| u2 | up-6 | **244.0 ms** | 4,031.29 | 663 | 0 |
| d2 | 既定 | 271.3 ms | 3,256.73 | 652 | 0.39 GiB |

- d1 は外れ値（初回・冷間）。**up-6 は既定より約 10% 高速**（244〜247 vs 271）。splits は 652→663 と増えるため、split 数そのものより CPU 仕事の HTP オフロードが効いている可能性。
- メモリ: up-6 で +775 MiB。up-12 で約 +1.55 GB（HTP ≈ 4.8 GB）、up-24 で約 +3.1 GB（HTP ≈ 6.4 GB）となり、11 GiB 窓と rpcmem の両面で厳しくなる。**up-N の LOAD_ONLY 曲線（N=12/24）を先に取り、載る上限を確認する**（Phase 64 の D 曲線手順）。
- 次の実装候補: 部分D のカーネル（IQ2_XXS/IQ2_XS/IQ2_S の MUL_MAT_ID）を追加して 30/48 ビジットへ。ただし今回の観測では IQ1 系も配置できているため、対象型の再確認が必要（`supported_mul_mat_id` のリストと実配置ログの突合）。

## §12 追記（03:15）: up-N 曲線と up-12 A/B（熱で無効）

### up-N LOAD_ONLY 曲線（GSQ、MemAvailable 10.94 GB）

| N | HTP buffer | 既定からの増分 |
| --- | --- | --- |
| 0（既定） | 3,256.73 MiB | - |
| 6 | 4,031.29 MiB | +774.56 |
| 12 | **5,489.29 MiB** | +2,232.56 |
| 24 | **8,309.66 MiB** | +5,052.93 |

- **up-24 は 8.3 GB で不成立**（AD の D 不採用 6,989 MiB を大きく超える）。up-12 は 5.49 GB で AD の C 構成（5.35 GB）並みだが、モデル 9.79 GB と合わせてメモリは厳しい。
- 層あたりの増分は N=6 で 129 MiB、N=12 で 186 MiB、N=24 で 210 MiB（後半の層ほど大きい）。

### up-12 decode A/B（同一セッション、8 threads）

| run | 配置 | decode | swap |
| --- | --- | --- | --- |
| d1 | 既定 | 227.6 ms | 0.06 GiB |
| u1 | up-12 | 958.3 ms | 0.90 GiB |
| u2 | up-12 | 1,292.5 ms | 1.23 GiB |
| d2 | 既定 | 703.6 ms | 0.32 GiB |

- **無効**: d1 227.6 → d2 703.6 と同じ既定構成が 3 倍悪化しており、run を追うごとに熱で崩れている。up-12 の 958/1292 も熱とメモリの影響で、配置の効果を分離できない。
- up-6 の初期結果（244〜247 vs 271）も、同じ熱ドリフトの影響を受けている可能性がある。**部分D の効果判定は冷却後の再測定が必要**。
- 今夜の連続測定は熱的に限界。以降の重い測定は間隔を空けるか、冷却を待つ。

### 次の候補（優先順）

1. 冷却後の up-6/up-12 A/B 再測定（交互、run 間 60 秒以上の間隔）。
2. 部分D のカーネル実装（gate/up の IQ1/IQ2 系 MUL_MAT_ID HTP）— 上記の効果確認後。
3. ホスト側の最適化（split 削減、PAD DMA64 のフラグ実装）。

## §13 追記（02:25）: 部分D の前提をコードで確認

- `ggml_hexagon_supported_mul_mat_id` の対応型は **Q4_0/Q4_1/Q8_0/IQ4_NL/MXFP4/Q4_K/Q5_K/Q6_K/Q3_K/Q2_K の 10 種のみ**。GSQ の gate/up である **IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS は非対応**で、その MUL_MAT_ID は CPU 実行。
- `override-up-6` で HTP buffer が +775 MiB になったのは、**テンソルのバッファだけが HTP に強制配置**され、対応チェックで op 自体は CPU のまま（HTP バッファは CPU から読める共有メモリ）である可能性が高い。この場合、up-6 の decode 改善（244〜247 vs 271）は**熱ノイズの疑い**が強く、部分D の効果とは言えない。
- したがって **部分D は「ID カーネルの IQ1/IQ2 系対応」が必須**（Phase 75 候補の 3 カーネル: IQ2_XXS/IQ2_XS/IQ2_S。GSQ では IQ1_S/IQ1_M も追加が必要）。実装は DSP の ID カーネル群（matvec + レイアウト）の拡張で、相応の規模。
- 当面の decode 上限は CPU gate/up に依存（現状 223〜228 ms/step）。次の現実的な改善候補は **prefill 側の F32 3D mix（n_tokens>1）の HTP 化**（prefill 11.8 t/s の短縮）と、**冷却後の up-6 再測定**（ノイズか実効果かの確定）。

## §14 追記（02:35）: 冷却後 up-6 A/B で「バッファのみHTP」は有害と確定

run 間 60 秒の間隔を空けた冷却 A/B（GSQ、decode 32-step、8 threads、MemAvailable 11.53 GB）:

| run | 配置 | decode | swap |
| --- | --- | --- | --- |
| d1 | 既定 | **216.5 ms** | 0 |
| u1 | up-6（バッファのみ HTP） | 257.7 ms | 0 |
| u2 | up-6 | 353.0 ms | 0.33 GiB |
| d2 | 既定 | **213.0 ms** | 0 |

- **既定（213〜216 ms）が up-6（258〜353 ms）より明確に速い**。up-6 は gate/up のバッファを HTP に移すだけで op は CPU のままなので、HTP 共有メモリ経由の読み出しが遅くなる。**部分D（バッファ配置のみ）は有害**と確定。
- 直近の熱ノイズを除いた **GSQ 既定 + 8 threads の最良値: 213〜216 ms/step（4.6〜4.7 t/s）**。
- 真の部分D には ID カーネルの IQ1/IQ2 対応が必要（§13）。実装規模は大きい。

### 現在の到達点

| 項目 | 値 |
| --- | --- |
| GSQ 既定 + 8 threads decode | **213〜216 ms/step（4.6〜4.7 t/s）** |
| GSQ 既定 + 8/6 prefill 512 | 11.8 t/s（冷却時） |
| 品質ゲート | PASS（argmax 64/64、NLL 差 -0.000135、t -0.045） |
| hash | `e7f0d71d…`（スレッド不変） |
| HTP buffer | 3,256.73 MiB |

### 次の一手

- 真の部分D（ID カーネルの IQ1/IQ2 対応）は DSP の大規模実装。着手する場合は Phase 75 の計画（up-N 曲線は取得済み、up-12 で 5.49 GB）に沿って段階的に。
- 代替: prefill 側の F32 3D mix HTP 化（prefill 11.8 t/s の短縮）。decode には効かない。
- 現状の到達点（AD 比 decode 1.7 倍、品質 PASS）で一度区切り、Vibe の判定を待つ選択肢もある。

## §15 追記（02:45）: クリーンアップと Phase 74 最終状態

- 不採用の Q4_0 requant モデル（10.84 GB）を端末から削除。`/data` 空き **22 GB**、モデルは GSQ 元（9.79 GB）のみ。
- Phase 74 の確定状態:
  - モデル: **GSQ Q2_K_XL**（SHA `df264db4…`、704 テンソル一致、品質ゲート PASS、hash `e7f0d71d…`）
  - 最良構成: **既定配置（13 IQ4_NL down を HTP）+ decode 8 threads / batch 6**
  - decode **213〜216 ms/step（4.6〜4.7 t/s）**、prefill 512 **11.8 t/s**（冷却時）、HTP buffer **3,256.73 MiB**
  - 品質: argmax 64/64、NLL 差 -0.000135、t -0.045、相関 平均 0.99917
  - 不採用: Q4_0 requant（decode 悪化）、バッファのみの部分D（decode 悪化）
- 次の大きなレバー（実装待ち）:
  1. ID カーネルの IQ1/IQ2 対応（真の部分D。up-12 で HTP 5.49 GB の曲線あり）
  2. prefill 側 F32 3D mix の HTP 化（prefill のみ）
- AD 常用（`65dd1c56…`）は不変。GSQ 採用の最終判断は Vibe。

## §16 追記（02:40）: F32 3D MUL_MAT フラグの実装と実測（不採用）

- host に `GGML_HEXAGON_F32_3D_MM`（既定 off）を追加: `supported_mul_mat` の F32 分岐で 3D を許可する。DSP は既存の `hvx_mm_4d`（バッチ次元ループ）が使えるため変更不要（新 host `b6999967…`）。
- 実測（GSQ、prefill 512、8 threads、MemAvailable 11.05 GB）:

| run | flag | prefill 512 | swap | dsp-error |
| --- | --- | --- | --- | --- |
| off1 | 0 | 46,610 ms（10.98 t/s） | 0.89 GiB | 0 |
| on1 | 1 | 79,054 ms（6.48 t/s） | 0.07 GiB | 0 |
| on2 | 1 | 83,765 ms（6.11 t/s） | 0.36 GiB | 0 |
| off2 | 0 | 160,222 ms（3.20 t/s、終盤の熱） | 0.15 GiB | 0 |

- flag on は **DSP エラーなしで動作**する（4D F32 経路が使える）が、**prefill は遅くなる**（mix の 3D matmul は小さく、HTP の per-op オーバーヘッドが上回る）。off1 と on1 の近接比較でも 10.98 vs 6.48 t/s。
- **F32 3D フラグは不採用**（既定 off のまま）。Phase 73 の F32 3D は本モデルの prefill には効かない。
- 残る大規模レバーは ID カーネルの IQ1/IQ2 対応のみ（DSP 実装、次 Phase 向け）。

## §17 追記（02:55）: IQ2 の ID カーネルを実装・実測（動作するが decode は大幅悪化）

### 実装（`GGML_HEXAGON_ID_IQ2=1`、既定 off）

- DSP: `hvx_mm_context` に `vec_dot_32x1_iq2f` を追加し、`hvx_mm_vec_dot_32x1` から `tiled_vec_dot_iq2f_32x1`（既存の IQ2F tiled カーネル）へ接続。`hvx_mm_init_vec_dot` の IQ2_XS/IQ2_XXS で設定。
- host: `supported_mul_mat_id` の型リストに IQ2_XS/IQ2_XXS をフラグ付きで追加。
- ビルド: skel `98480e26…`、host `822fbffc…`（変種として `variant-iq2` に配置、標準 lib は不変）。

### 実測

**replay（4 token、8 threads）**:

| flag | rc | hash | HTP buffer | first token | logit |
| --- | --- | --- | --- | --- | --- |
| off | 0 | `e7f0d71d…`（基準） | 3,256.73 MiB | 182416 | 27.1040077 |
| on | 0 | `eba4cebf…` | **5,200.73 MiB** | 182416 | 27.0907803 |

- flag on は **DSP エラーなしで動作**。IQ2 gate/up が HTP に載り（+1,944 MiB）、logit 差は 0.013（同一量子化重み、異なるカーネル演算として妥当）。

**decode A/B（32-step、8 threads、60 秒間隔、MemAvailable 11.23 GB）**:

| run | flag | decode | HTP buffer | swap |
| --- | --- | --- | --- | --- |
| off1 | 0 | 269.2 ms | 3,256.73 | 0.51 GiB |
| on1 | 1 | **936.3 ms** | 5,200.73 | 1.39 GiB |
| on2 | 1 | guard 停止（RESULT なし） | 5,200.73 | 1.50 GiB |
| off2 | 0 | 313.1 ms | 3,256.73 | 0.27 GiB |

- **IQ2F の ID dot は decode では非常に遅い**（936 ms vs 269 ms）。rpcmem も +1.94 GB で swap が増え、2 本目は guard 停止。
- 原因: IQ2F の tile unpack が M=8 の decode では重い（fork のコメント「IQ2 の HTP unpack は gather 無効時は CPU より遅い」と整合）。
- **不採用**（既定 off のまま）。真の部分D は IQ2 の高速 ID カーネル（gather 併用など）が必要で、現状では効果なし。

## §18 追記（03:10）: IQ2 ID + gather 併用も不採用、最適化探索の総括

### gather 併用の実測（flag on + `GGML_HEXAGON_IQ2S_GATHER=1`）

| run | id/gather | decode | HTP buffer | swap |
| --- | --- | --- | --- | --- |
| off1 | 0/0 | 829.2 ms（高温） | 3,256.73 | 0.04 GiB |
| on_g1 | 1/1 | 846.1 ms | 5,200.73 | 1.13 GiB |
| on_g2 | 1/1 | 881.3 ms | 5,200.73 | 0.41 GiB |
| off2 | 0/0 | **225.3 ms** | 3,256.73 | 0 GiB |

- gather を併用しても IQ2 ID カーネルは約 850 ms のままで、**CPU gate/up の既定（冷却時 213〜225 ms）に遠く及ばない**。gather は ID 経路の IQ2F dot を高速化しない。
- IQ2 の ID カーネルは数値的には正しく動作する（replay で first token 一致、logit 差 0.013）が、性能面で不採用。

### 最適化探索の総括（すべて同一セッション A/B で実測）

| 施策 | decode | 判定 |
| --- | --- | --- |
| 既定 + 6 threads | 403〜555 ms | 基準 |
| **既定 + 8 threads（採用）** | **213〜225 ms** | **最良** |
| パスC（Q4_0 requant、24 down HTP） | 343〜357 ms | 不採用 |
| バッファのみ部分D（up-6） | 258〜353 ms | 不採用 |
| IQ2 ID カーネル（gate/up HTP 5.2 GB） | 846〜936 ms | 不採用 |
| IQ2 ID + gather | 846〜881 ms | 不採用 |
| F32 3D フラグ（prefill） | 6.1〜6.5 t/s（既定 11.0） | 不採用 |

### 結論

- **GSQ Q2_K_XL 既定（13 IQ4_NL down を HTP）+ decode 8 / batch 6 threads が最良**: decode **213〜225 ms/step（4.4〜4.7 t/s）**、prefill **11.8 t/s**、品質 PASS、hash `e7f0d71d…`。
- これを超えるには IQ2F の ID dot を高速化するカーネル研究（vgather の適用、タイルレイアウトの再設計）が必要で、本セッションの範囲では未到達。
- AD 常用（`65dd1c56…`）は不変。GSQ 採用の最終判断は Vibe。
