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
