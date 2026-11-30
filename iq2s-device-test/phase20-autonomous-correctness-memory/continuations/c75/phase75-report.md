# Phase 75 - decode 内訳の測定（準備と現状）

## §0 現状

- **タスク1（decode 内訳、最優先）の準備完了**: 既存の android build の `libggml.so` には split timing が含まれておらず（`ggml-sched-split` 文字列なし）、`GGML_SCHED_SPLIT_TIMING` が効かないことを確認した。原因は split timing が **`libggml-base.so`** にコンパイルされるためで、rebuild 後の `libggml-base.so` `b6163781…` には文字列が含まれる。
- `variant-split`（標準 lib + 新 `libggml`/`libggml-base`/`libggml-cpu`）を端末に配置済み。
- 内訳 run（8 step、`SWAP_LIMIT=1200000` の診断用緩和、`GGML_SCHED_SPLIT_TIMING=1`）は **メモリ不足で失敗**（開始 MemAvailable 4.13 GB、前景が haruvoice で cleanup 後も回復せず、probe が SIGTERM で停止、swap 3.5 GiB）。**11 GiB 窓（実質アイドル時）まで待機が必要**。

## §1 測定手順（確定版）

1. `clean_runs.sh` → cleanup（前景以外を force-stop）→ MemAvailable 確認。
2. warmup（8 step、標準 lib）→ 直後に本 run。
3. 本 run: `P44_NTHREADS=8 GGML_SCHED_SPLIT_TIMING=1 LIBDIR=<variant-split> PT=5 NB=32 NUB=32 ... p62_probe.sh <tag> 8`。
4. `ggml-sched-split` 行（id / backend / nodes / avg_us / sync / copy / compute）と `ggml-sched-wait` 行を取得し、CPU 合計と HTP 合計、上位 split を集計。
5. 判定: CPU compute（gate/up 読み）vs sync（split 境界）の比。前者が支配なら tail-skip、後者なら PAD DMA64 の見積りへ。

## §2 端末状態（17:45）

- MemAvailable 4.13 GB（前景アプリが heavy、cleanup 後も不足）、`/data` 空き 22 GB、残存 probe なし、追加再起動なし。
- 標準 lib は不変（host fac8335e / skel f7def940 / base は旧版）。`variant-split` は診断用。

## §3 次の一手

- 端末が実質アイドル（前面が軽い・他プロジェクト run なし）になった時点で §1 の手順を実行。
- 窓が取れない場合は Phase 75 の他タスク（prefill batch 6/8 の冷却 A/B、軽作業）を先に進める。

## §4 追記（18:55）: split timing の実測（新常用構成、variant-split）

- 実行: `SPLIT_TIMING=1`（probe script の変数。`GGML_SCHED_SPLIT_TIMING` はスクリプトが上書きするため）、`LIBDIR=variant-split`、8 step、MemAvailable 10.92 GB、swap 0.45 GiB、decode 317.0 ms/step。
- `ggml-sched-split` 行 6,520（5 グラフ対 × 1,304）と `ggml-sched-wait` 行 18 を取得。
- 最終グラフ（decode 相当）の集計:

| 項目 | 値 |
| --- | --- |
| CPU compute | **338.3 ms** |
| CPU sync（split 境界） | **327.5 ms**（652 split × 約 0.50 ms） |
| HTP compute | 18.9 ms |
| 上位 CPU split | id 0（178 nodes）**131.3 ms**、13-node の MoE ブロックが 3.5〜4.7 ms で約 48 個（合計 ~170 ms） |

- 参考（最初のグラフ = prefill 相当）: CPU compute 1,820 ms、CPU sync 322 ms、HTP 95 ms。

### 解釈

- **CPU compute（gate/up 読み + Q2_0 down + router）と split sync が同程度**（338 vs 328 ms の nominal）。壁時計 317 ms を下回る合計は、sync が compute とオーバーラップしていることを示す。
- Phase 63（旧構成）は compute 1.484 s vs sync 0.150 s で compute 支配だったが、**新構成では split 境界コストの相対比が大幅に上昇**。down を HTP に移したことで CPU セグメントが細かく分割され、境界同期が増えたと解釈できる。
- 判定: **「split 境界」説が優勢**（少なくとも無視できない）。Phase 75 の分岐規則に従い、次は split 同期の削減策を検討する。候補: ①fork の `GGML_HEXAGON_SPLIT_NOSYNC` 等の split オプションの効果測定（実装不要・即試行可）、②PAD DMA64 の見積り、③tail-skip は CPU compute 側の削減として並行候補。

## §5 次の一手

1. `GGML_HEXAGON_SPLIT_NOSYNC`（および SPLIT/SPLIT_ALIAS）の効果を同一セッション A/B で測定（冷却・60 秒間隔）。
2. 効果が小さければ PAD DMA64 の見積り、tail-skip の順で判断。

## §6 追記（20:28）: prefill batch 6/8 の冷却 A/B で **batch 8 優位**を確定

- 実行: `gate with`（ロック free・MemAvailable 10.47 GB の窓）、GSQ 既定、8 threads、batch 6/8 交互 4 run（run 間ギャップなし）。

| run | batch | prefill 512 | swap | 有効性 |
| --- | --- | --- | --- | --- |
| a1 | 6 | 75,289 ms（6.80 t/s） | 1.47 GiB | 有効（上限内） |
| b1 | 8 | **56,561 ms（9.05 t/s）** | 0.001 GiB | 有効 |
| b2 | 8 | **58,055 ms（8.82 t/s）** | 0.25 GiB | 有効 |
| a2 | 6 | 66,139 ms（7.74 t/s） | 0.18 GiB | 有効 |

- **batch 8 が優位**（平均 8.94 vs 7.27 t/s、+23%）。a1 は初回の冷間（swap 1.47 GiB）で不利だが、a2（暖間 7.74）と b1/b2（9.0/8.8）を比べても batch 8 が上。
- 以前の「batch 6 優位」は熱と冷間キャッシュの影響で、順序を考慮した今回の結果を優先する。**推奨: decode 8 / batch 8**（同一値でシンプル）。
- 注意: 開始 MemAvailable 10.47 GB（11 GiB 規則には未達）だったが、各 run の swap は 1.5 GiB 以内で有効。次回は 11 GiB 窓で再確認するのが望ましい。

## §7 次の一手: tail-skip 実験

- decode 内訳（§4）で CPU compute 338 ms が大きいため、tail-skip（最終 visit の下位 expert の読み飛ばし）を実験フラグで実装する。
- 実装位置の候補: ルータの top-k 直後で、下位 probs をゼロ化し ids を既存 expert に remap する（読み・計算の skip が実際に効くかは要測定）。L1（visit 18-29）は触らず、最終 visit（30-41）から。
- 採用時は Phase 65 手順で新 hash 凍結 + 64-step 品質ゲート（argmax/NLL t）。

## §8 追記（00:15）: tail-skip 第一段を実装（無条件 8th スロット drop 版）

### 実装

- `src/llama-graph.cpp` の `llm_graph_context::build_moe_ffn`: `GGML_HEXAGON_TAIL_SKIP=1` かつ `il` が最終 visit（30〜41）のとき、top-k 後の `selected_experts` の最終スロットを先頭 expert に remap し、`weights` の最終スロットを 0 に（view + concat + scale で実装、renorm なし）。remap は `moe_cache->build_lookup` より前。
- 注: 承認済みの thr=0.08 条件（rank≥7 で重みが小さい場合のみ）は未実装。第一段として**無条件で 8th スロットを drop** する強い版で動作確認を優先した。条件付き版は本結果を見てから。
- ビルド: Android `libllama.so` **`fd225bd8…`**（`variant-tail` = variant-split + 新 libllama。標準 lib は不変）。
- skip 率（設計値）: 12 visit × 1/8 スロット = 最終 visit の 12.5%、全体では 48 visit 中 12 visit 分の 1/8 ≈ 3.1%。

### 動作確認（replay 4 token、MemAvailable 8.4 GB）

| flag | rc | first token | logit | HTP buffer | 備考 |
| --- | --- | --- | --- | --- | --- |
| off | 6（swap 1.54 GiB で guard 停止） | 182416 | 27.1040077 | 3,256.73 | 新 libllama で flag-off は基準 token 一致 |
| on | 0（完走） | 182416 | **27.0992985**（差 0.0047） | 3,256.73 | DSP エラー 0 |

- **flag on は正常に動作**（モデルロード・decode 継続、first token 一致、logit 差は小さい）。DSP エラーなし。
- flag-off は swap 超過で停止（メモリ窓不足）。新 libllama は現行ソース由来のため、flag-off hash が標準 `e7f0d71d…` と一致するかは 11 GiB 窓での再確認が必要。

### decode A/B（4 run、60 秒間隔）— 無効

- 全 run が swap 405k〜430k pages（1.55〜1.64 GiB）で guard 停止（RESULT なし）。開始 MemAvailable 9.88 GB と不足。logit は off 27.2926292 / on 27.3114548（同一 first token 149881）で、flag の効果自体は出ている。
- **速度測定は 11 GiB 窓で再実行が必要**。

### 次の手順

1. 11 GiB 窓で flag-off/on の decode 32-step A/B（60 秒間隔）と flag-off replay hash の確認。
2. 64-step 品質ゲート（flag on vs off の CPU 参照）で argmax 一致率と NLL 差を取得（目安 argmax ≥62/64）。
3. 品質が許容なら thr=0.08 条件付き版（rank≥7 のみ）を実装して再評価。不採用ならフラグ既定 off のまま。

## §9 追記（00:50）: tail-skip A/B・品質はナイトキューへ

- 00:26〜00:49 に cleanup → tail-skip A/B → 64-step 品質の連鎖を `gate with --min-mem 11` で試行したが、cleanup 後の MemAvailable 9.58 GB から待機中に 7.6 GB まで低下し、11 GiB 窓に届かず。無駄な待機を避けるため連鎖を停止し、保持者プロセスの死亡を確認して `gate release --yes` でロックを解放した（.lock.released に退避）。
- 対策として **ナイトキューに投入**: `D:\npu-gate\jobs\02-inkling-tailskip.job`（`# npu-mem=11`、`# project=inkling2`）。内容は tail-skip decode A/B（ts_ab.sh）と 64-step 品質（ts_quality.sh）。
- runner は未起動。就寝前に `bash /d/npu-gate/npu-queue-runner.sh --watch > /d/npu-gate/runner.out 2>&1 &` を起動すれば、11 GiB 窓ができ次第 A/B と品質が実行され、`done/` と `summary.log` に結果が出る。
- 現在の端末: MemAvailable 7.6 GB（アプリ占有）、`/data` 空き 29 GB、uptime 7 日 0 分（追加再起動なし）。

## §10 追記（01:30）: tail-skip 第一段（無条件版）を実測 → **不採用**

### 経緯

- ナイトキューのジョブ `02-inkling-tailskip` は runner の `--min-mem 11`（11 GiB = 11,534,336 kB）に届かず **rc=76 で失敗**（2,079 秒待機、last 8.6 GB）。端末のアイドル時上限は約 10.5 GB（9.8 GiB）で、11 GiB はこの構成では到達不能。
- 代替として cleanup（MemAvailable 10.54 GB）直後に `gate with` で tail-skip A/B と 64-step 品質を実行した（開始 10.47 GB、各 run の swap を記録）。

### decode A/B（32-step、60 秒間隔、variant-tail）

| run | flag | decode | swap | 有効性 |
| --- | --- | --- | --- | --- |
| off1 | 0 | guard 停止 | 1.61 GiB | 無効 |
| on1 | 1 | 385.98 ms | 0.24 GiB | 有効 |
| on2 | 1 | 416.99 ms | 0 GiB | 有効 |
| off2 | 0 | **315.44 ms** | 0.59 GiB | 有効 |

- 同一セッションの有効 run 比較で **tail-skip はむしろ遅い**（386〜417 vs 315 ms）。remap の graph op 追加と、重複 expert の vec_dot が無駄打ちされるため。**帯域律速ではなく計算律速**という裁定。

### 64-step 品質（flag off vs on、variant-tail）

| 指標 | 値 | 基準 | 判定 |
| --- | --- | --- | --- |
| argmax 一致 | **16 / 64** | ≥62/64 | **FAIL** |
| NLL 平均差（on - off） | **+7.9859** | 有意差なし | **FAIL**（t=9.29） |
| logit 差 mean_abs / max_abs | 3.474 / 39.958 | - | 大きい |
| 相関 最小 / 平均 | 0.0056 / 0.7126 | - | 低い |
| off argmax が on top10 内 | 27 / 64 | - | 低い |

- **品質は大幅悪化**（NLL +7.99、argmax 16/64）。最終 visit の 8th expert を無条件に落とすのは強すぎる。

### 結論と判定

- tail-skip（無条件 8th スロット drop）は **速度・品質の両面で不採用**。`GGML_HEXAGON_TAIL_SKIP` は既定 off のまま保持する。
- thr=0.08 条件付き版は、無条件版の速度が既に負けているため**優先度を下げる**（実装する場合も品質改善と引き換えに速度利得は見込み薄）。
- 11 GiB 窓は本構成の端末上限（約 10.5 GB）では達成不能。以後の「11 GB」判定は 10.5 GB 級の窓 + swap 1.5 GiB 有効性で読み替える運用が現実的（Vibe の判断を仰ぐ）。

## §11 追記（02:00）: split 系オプション（GGML_HEXAGON_SPLIT）の A/B → 有意差なし

- 標準 lib で `GGML_HEXAGON_SPLIT` 0/1 の decode 32-step A/B（交互 4 run、60 秒間隔、開始 MemAvailable 10.67 GB）:

| run | split | decode | swap |
| --- | --- | --- | --- |
| off1 | 0 | 303.75 ms | 0.50 GiB |
| on1 | 1 | **221.13 ms** | 0 GiB |
| on2 | 1 | 285.75 ms | 0.69 GiB |
| off2 | 0 | **219.05 ms** | 0.03 GiB |

- split on 平均 253 ms、off 平均 261 ms で**有意差なし**。off1 303 → on1 221 → on2 286 → off2 219 と熱状態の振動が ±30% あり、split の効果は分離できません。
- **数値は完全一致**（first token 149881・logit 27.2926292 が全 run で同一）。split はホスト/DSP の作業分割で、正しさは保たれるようです。
- 結論: split オプションは「無効化の根拠なし、採用の根拠もなし」。既定 off のまま。PAD DMA64 の見積りは引き続き保留。

## §12 追記（02:00）: 現状の総括

- 今回の Phase 75 追加施策の実測結果:
  - tail-skip（無条件 8th drop）: **不採用**（decode 386〜417 vs 315、64-step 品質 argmax 16/64・NLL +7.99）。
  - split オプション: 有意差なし（熱ノイズ）。
- **現在の最良は GSQ 既定 + 8/8 threads（213〜225 ms/step、prefill 8.9 t/s）のまま**。
- 端末の熱振動が大きく、1 セッション内でも ±30% 変動するため、今後の比較は同一構成の反復（交互 4 run 以上）と中央値での判定が望ましい。
- 11 GiB 窓は本構成では到達不能（アイドル上限約 10.5 GB）。以後は「10.5 GB 級の窓 + 各 run の swap 1.5 GiB 以内」を有効性基準とする運用を提案。
