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
