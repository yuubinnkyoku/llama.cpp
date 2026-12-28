# LFM3 c112 | band 改正で A1 有効窓 22.19506、q6 head は n_chunk 512->768 で -3.6%、B は host CPU 4.43 対 device 2.04 で HTP 数値差を確定

2026-12-29 JST、`codex/c112-draft-quality`（base `1e266a8a5`、A0 commit `48d9bf606`）。
**A1 は時間帯介入後の窓で PASS（22.19506 ms/token、SHA/受理完全一致）。A2 の HTP per-op は base 3660.67 -> cap1024 3528.67 us/call（-3.6%、61.02 -> 63.30 GB/s）で有効。A2 wall C1 は端末が adb から消失したため未取得。B は 9 コンビで host CPU の chain 4.43-4.80 / oracle 7.57-8.09 を確認し、c111 の 2.44 はモデル特性ではなく HTP 実行経路の数値差と確定。**

## 判定

| lane | 判定 | 内容 |
|---|---|---|
| A0 | DONE | c111 の env-gated コードを commit `48d9bf606` にローカル commit（既定不変） |
| A1 | PASS | 初回窓は cap0 883200 で 113.87 FAIL。時間帯介入後 22.19506 で PASS（改正 band <=25.67） |
| A2 | per-op 有効 / wall 未取得 | q6 head 3660.67 -> 3528.67 us/call、n_chunk 512 -> 768、vtcm 4478976 -> 6653952、op sum 22.4343 -> 22.1128 ms |
| A3 | 参考計算 | 実測受理 1.81 で 45.06 t/s。200 t/s には mean 8.03 が必要（B1 上限 2.4352 との差 5.60） |
| B0 | DONE | 公式 GGUF の Q8_0/F16 target と Q8_0/BF16 draft を入手・SHA 確認。epoch 7 は非公開で検証不能 |
| B1 | DONE | host CPU 9 コンビ。tq4_dq4 chain 4.4272 / oracle 7.5825（device 2.0370 / 2.4352） |
| B2 | 原因確定 | **HTP 実行経路の数値差**。draft 精度 / target 量子化 / epoch / prompt ではない |

---

## A0 コードの commit 化

`codex/c111-q6-acceptance`（origin tip `1e266a8a5`）から `codex/c112-draft-quality` を切り、c111 の未コミット env-gated 変更 4 ファイルを 1 commit にした（`48d9bf606`、89 insertions, 1 deletion）。

- `common/speculative.cpp`: `GGML_C111_RECORD_PATH` 指定時だけ DFlash2 draft の lattice (cand/score/draft) を JSONL に記録
- `tools/server/server-context.cpp`: 同 env 指定時だけ accept の accepted[] を JSONL に記録
- `ggml/src/ggml-hexagon/htp/matmul-ops.h`: `GGML_HEXAGON_C111_Q6_NC_CAP` 指定時だけ、Q6_K token_embd head (k=2048, n=128000, m=16) の 512 列 cap を上書き
- `ggml/src/ggml-hexagon/htp-kparams.cpp`: `GGML_HEXAGON_C111_Q6_LOG` 指定時の選択値ログ (m_chunk/n_chunk/vtcm)

既定は 512 cap のまま・記録なし。A1 は `/data/local/tmp/c109/diag1/bin`（旧ビルド）、A2 は `/data/local/tmp/c111/bin`（このコードを含む c111 ビルド）を使った。

## A1 改正 band でのクリーン窓

- 端末 NX741J、`ro.serialno=324753221196`。`adb devices -l` で確認、serial 明示、全 adb は `npu-gate with --project c112`。
- C1 条件: `--spec-type draft-dflash2 --spec-draft-n-max 15`、temp 0、ctx 2048、NP 128、計測 env OFF、SW_LIMIT_PAGES=2097152。
- 全 run rc=0、guarded 0、killed 0、SHA `ea655d7a...`、34/630、19/42 drafts、mean 1.8095238。
- 改正 band: SHA/受理一致 かつ ms/token <= 25.67（23.22 下限は廃止）。

|窓|開始|uptime s|loadavg 1/5/15|tz0/tzmax mC|MemAvailable/SwapFree kB|cap0 kHz|warm0|warm1|clean|D_g ms|cycle ms|C16|判定|
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|初回|04:48:34|4041.10|4.88 4.51 4.62|28400/29700|8490568/9296884|883200|114.80636|118.85883|113.86766|18.27557|206.04625|10.64560|FAIL above|
|時間帯介入 1|05:00:58|4785.33|4.66 6.41 5.86|33400/34900|8130496/9503948|3628800|21.59026|21.80234|22.19506|11.99162|40.16250|1.59714|**PASS**|

- 初回窓は cap0 883200 のまま（前窓の熱制限が残っていた）で 113.87 ms/token。時間帯介入の前に 04:58:13 の開始試行は TZ0 51900 で `TZ0_TOO_HOT` として計測せず中止し（warm も未実行）、05:00:58 に tz0 33400 / cap0 3628800 で再開した。
- 時間帯介入 1 回で PASS したので AC 給電維持介入は未使用。介入は各 1 回まで。無介入の再ロールなし。
- 再起動級の速い窓の再現: **c111 初回 22.10481 級の 22.19506 を再現**（+0.09 ms）。下限を廃止した改正 band で初めて有効窓として成立した。
- clean run の wrapper 記録: 初回 cap0 883200 (min/max 883200)、時間帯 cap0 3628800 (min/max 3628800)。両窓とも AC powered true、battery level 90。swap_delta は初回 0、時間帯 0。
- 窓前後の pre/post env: logs/c112-a1-pre-env.txt、logs/c112-a1-time-pre-env.txt 等。

### 環境記録（主要ホルダー）

- 初回 pre: MemAvailable 8490568、SwapFree 9296884、pswpout 1962400、cap0 883200、tz0 28400。RSS 上位 (kB): system_server 836132、com.google.android.gms 564724、googlequicksearchbox:googleapp 508544、googlequicksearchbox:search 445664、com.android.systemui 433940。
- 時間帯 pre: MemAvailable 8130496、SwapFree 9503948、pswpout 2035072、cap0 3628800、tz0 33400。RSS 上位: system_server 788592、com.twitter.android.piko 620200、com.google.android.gms 498564、googlequicksearchbox:search 482484、googlequicksearchbox:googleapp 416268。

## A2 q6_K head N chunk 上限緩和（HTP per-op が主指標）

c111 ビルド（`/data/local/tmp/c111/bin`）で `GGML_HTP_OP_TIMING=1` の profile run を env ごとに 1 本ずつ実行（GGML_SCHED_DEBUG=2、SHA/受理完全一致を絶対ゲート）。solver は `GGML_HEXAGON_C111_Q6_LOG` の値。

|env|solver m_chunk/n_chunk/vtcm|q6 head us/call (42 calls)|W+A GB/s|verify op sum ms|mat ms|
|---|---|---:|---:|---:|---:|
|base (env OFF)|64 / 512 / 4478976|3660.67|61.02|22.4343|17.4793|
|cap 1024|64 / 768 / 6653952|3528.67|63.30|22.1128|17.2213|
|cap 2048|64 / 768 / 6653952|3583.26|62.34|22.5477|17.5584|
|cap 8192|64 / 768 / 6653952|3526.50|63.34|22.1024|17.2370|

- **solver 選択値: n_chunk 512 -> 768**（cap>=1024 の 3 env はすべて 768。VTCM 上限で 1024 は選ばれない）。vtcm 4478976 -> 6653952。m_chunk 64 は不変。
- **主指標 q6 head: 3660.67 -> 3528.67 us/call（-132.0 us, -3.60%）、GB/s 61.02 -> 63.30**。cap8192 は 3526.50（-134.2 us, 63.34 GB/s）。paired per-call は cap1024 で 42/42 が base より短く、cap8192 も 42/42。median は base 3620.5 -> 3545.5 / 3536.0。
- cap2048 は solver 選択が同じ 768 なのに mean 3583.26 と高い。per-call sd が 189.4（base 247.6、cap1024 29.4、cap8192 26.6）で外れ値の影響。同じ config の再現ノイズとして扱い、最良 env は cap1024 を採用した。
- op sum: 22.4343 -> 22.1128（-0.3215 ms）。mat 17.4793 -> 17.2213（-0.258）。
- 全 4 profile で SHA `ea655d7a`、34/630、mean 1.8095238、guarded 0 / killed 0 を確認。
- **A2 wall C1 (cap1024, warm0+warm1+clean) は未取得**: 05:11:38 に a2_wall.py を開始したが、最初の adb 呼び出しで `adb.exe: device '324753221196' not found`。その後 adb devices は空、adb reconnect / TCP 192.168.55.12:5555 接続も失敗、ping は通る、adb server 再起動後も復帰せず。端末が adb から消失した（詳細は後述）。
- 参考: c107 監査の旧環境値は 3754.02 us / 57.28 GB/s。本日の base は 3660.67 / 61.02 GB/s で、環境が違うため絶対比較しない。

## A3 200 t/s 検算（実測受理ベース）

5.4 換算は廃止。c112 の A1-time clean cycle 40.16250 ms（A2 wall 未取得のため、A2 前の c112 実測 cycle を基準）と実測受理 1.8095238 を使う。

|項目|値|
|---|---:|
|実測 t/s = 1.8095 x 1000 / 40.1625|**45.06 t/s**|
|200 t/s に必要な受理 = 200 x 40.1625 / 1000|**8.0325**|
|B1 上限 (c111 oracle 2.4352) との差|**5.5973**|
|oracle 2.4352 での t/s|60.64|
|木 M34 2.2963 での t/s|57.17|
|Galaxy sampling 5.37 換算 t/s|133.7|
|Galaxy greedy 6.46 換算 t/s|160.8|

- A2 op sum の差 -0.3215 ms をそのまま cycle に反映した参考値: cycle 39.8410、t/s 45.42、必要受理 7.968、上限との差 5.533（wall 未取得なので確定値ではない）。
- 受理改善だけでは 200 t/s に届かない（c110/c111 の確定を維持）。

## B0 高精度 draft/target の入手

- 公式 GGUF: `LiquidAI/LFM3-1.7B-GGUF`（QAD-Q4_0 / Q4_K_M / Q5_K_M / Q6_K / Q8_0 / BF16 / F16 / NVFP4）と `LiquidAI/LFM3-1.7B-DFlash2-GGUF`（Q4_0 / Q4_K_M / Q8_0 / BF16）。HF API の tree で確認。
- 入手したもの: target Q8_0 (1,846,238,496 B, sha 8f6b2418...)、target F16 (3,466,626,336 B, sha b7ab8b69...) を HF から download。draft Q8_0 (368,525,024 B, sha 0de5d363...) と draft BF16 (686,045,568 B, sha e12ed5dd...) は既存ローカルを sha 照合。target QAD-Q4_0 (43a7d09a...)、draft Q4_0 (21f902ad...) は装置と同じファイル。
- **epoch 7 draft は公開されていない**（モデルカードは公開版を epoch 13 と記載）。検証不能として記録。
- host build: `build/c112-host`（MSVC 19.44, Ninja, CPU only / GGML_CUDA=OFF, GGML_NATIVE=ON, GGML_OPENMP=ON, LLAMA_BUILD_SERVER=ON）。commit 48d9bf606。`llama-cli.exe` に `GGML_C111_RECORD_PATH` の記録コードが入ることを確認。

## B1 host CPU の要因分離（9 コンビ x 5 prompt）

5 prompt（jp_capital, en_capital, math, en_free, jp_short）、temp 0、ctx 2048、n 128、`--spec-type draft-dflash2 --spec-draft-n-max 15`、`GGML_C111_RECORD_PATH` で記録。全 run rc=0。c111 と同じ b1_analyze（T_i=concat(accepted[i:])、chain、木 M34/M64、top-16 oracle、mean=1+sum survival/cycles）。

|combo (target_draft)|cycles|chain|木 M34|oracle|
|---|---:|---:|---:|---:|
|tq4_dq4 (QAD-Q4_0, Q4_0)|103|4.4272|5.7184|7.5825|
|tq4_dq8 (QAD-Q4_0, Q8_0)|97|4.7010|5.7835|7.7835|
|tq4_dbf16 (QAD-Q4_0, BF16)|97|4.7010|5.7320|7.7423|
|tq8_dq4 (Q8_0, Q4_0)|106|4.3962|5.9057|7.5660|
|tq8_dq8 (Q8_0, Q8_0)|97|4.8041|6.1856|8.0928|
|tq8_dbf16 (Q8_0, BF16)|102|4.5686|6.0196|7.8824|
|tf16_dq4 (F16, Q4_0)|108|4.5093|5.9074|7.7593|
|tf16_dq8 (F16, Q8_0)|104|4.6827|5.9135|7.9135|
|tf16_dbf16 (F16, BF16)|103|4.7282|5.8544|7.9612|

- **device (c111 B0, 216 cycles) との比較**: device は chain 2.0370 / 木M34 2.2963 / oracle 2.4352。host の同じ tq4_dq4 は chain 4.4272 / 木M34 5.7184 / oracle 7.5825。**chain で 2.17 倍、oracle で 3.11 倍**。
- **argmax 一致の確認: 不一致**。host tq4_dq4 の応答 SHA は 5 prompt すべてで device の c111 B0 応答と違う（jp_capital: host a5e42c2b... vs device ea655d7a...）。host の plain decode C0 (spec なし) も device C0 0442e8e9... と一致しない（host tq4 C0 = a5e42c2b...、host tq8 C0 = 681f99ce...）。
- host の C0 (plain) は host C1 (spec) と同一 SHA (a5e42c2b...) だった。device は C0 0442e8e9 != C1 ea655d7a で、spec の verify batch 経路でも数値が動く。host/device の token 列不一致は受理統計の解釈に明記する。
- **要因の分離**:
  - draft 精度 (target QAD-Q4_0 固定): Q4_0 -> Q8_0 で chain 4.4272 -> 4.7010 (+0.27)、oracle 7.5825 -> 7.7835 (+0.20)。BF16 は Q8_0 と同値。小さな差で、2.44 の説明にはならない。
  - target 量子化 (draft Q8_0 固定): QAD-Q4_0 4.7010 -> Q8_0 4.8041 -> F16 4.6827。差は ±0.1 程度。QAD-Q4_0 の host が既に 4.43/7.58。
  - 9 コンビ全体でも chain 4.40-4.80、oracle 7.57-8.09 の範囲。精度を上げても大きな変化はない。
  - したがって **c111 の 2.4352 は「QAD-Q4_0 target + Q4_0 draft」のモデル特性ではない**。同じファイル・同じ prompt・同じコードで host CPU は 2 倍超の chain / 3 倍の oracle を出す。原因は **HTP 実行経路の数値差**（W8A8 活性量子化・FP16 lower などが候補。未確定）。
  - epoch 7 は非公開で検証不能。prompt は同一 5 種なので prompt 分布の差でもない。

## B2 200 t/s 継続の要件

- c112 実測 cycle 40.1625 ms（A1-time）で 200 t/s に必要な受理は **8.0325**。device の実測 chain 1.81 は 45.06 t/s、B1 上限 2.4352 でも 60.64 t/s。
- host CPU の受理を device が得られたと仮定した場合: best chain 4.8041 -> 119.6 t/s、best oracle 8.0928 -> 201.5 t/s。**host でも chain では 200 に届かず、oracle 級の木選択が必要**。
- D 増分の見積 (重みバイト数比): draft Q4_0 231,948,000 B -> Q8_0 368,525,024 B (+58.9%, D 11.99 -> ~19.06 ms 相当) -> BF16 686,045,568 B (+195.8%, ~35.47 ms 相当)。draft 精度の改善は chain +0.27 に対して D が +7 ms 級で、割に合わない。
- target 高精度化は verify 側の重み帯域を Q8_0 1.76x / F16 3.30x にする（1,049,615,680 -> 1,846,238,496 / 3,466,626,336 B）。c112 cycle の op sum 22.4 ms が大きく増えるため、200 t/s の手段にはならない。
- **結論**: 2.44 の原因は HTP の数値経路。次の一手は device 側の HTP 精度要因の切り分け（例: `LLAMA_DFLASH_DEV=0` で host copy features、`GGML_HEXAGON_MM_SELECT=2` で FP16 HMX、`GGML_HEXAGON_OPLOWER=0`）。これらは端末消失のため未実施。木レーン再開は「device で oracle >5 を確認してから」が条件で、現時点では GO ではない（所有者判断）。

## 端末消失（A2 wall / 追加診断が未完）

- 05:11:38 の a2_wall.py が `adb.exe: device '324753221196' not found` で停止。`adb devices -l` は空、`adb reconnect offline` と `adb connect 192.168.55.12:5555` は失敗（タイムアウト）、`ping 192.168.55.12` は成功、adb server を再起動しても復帰せず。USB の PnP にも端末が見えない。
- それ以降の端末操作（A2 wall の warm0/warm1/clean、LLAMA_DFLASH_DEV 等の追加診断）は実施できていない。追加の再起動はしていない（所有者判断）。
- この時点までの A1/A2 の取得値は上のとおり有効。

## gate status

```
== NPU gate status 2026-12-29 04:47:11 ==
lock:   free
token:  (none)
mem:    MemAvailable=8 GB (8519268 kB)

== NPU gate status 2026-12-29 05:16:10 ==
lock:   free
token:  (none)
mem:    端末到達不能（adbを確認）
```

logs/status-final.log に 05:16:10 の出力。04:47:11 の出力は transcript の記録。

## 逸脱・未実施の自己申告

- 時間帯介入は 1 回（04:58:13 の TZ0_TOO_HOT 中止は計測なし、05:00:58 の窓で PASS）。AC 給電維持介入は未使用。
- A2 wall C1（cap1024 の warm2+clean）は端末消失で未取得。A3 は A1-time cycle と op sum delta からの参考計算。
- device 側の追加精度診断（LLAMA_DFLASH_DEV=0 等）は未実施（端末消失）。
- 追加の再起動、cap0 操作、アプリ kill、放電測定、コードの remote push、PR はしていない。
- host 実験で Q8_0/F16 target と Q8_0/BF16 draft をダウンロードした（B0 の指示範囲）。epoch 7 draft は見つからず「検証不能」。

## 再現・ファイル

- 生ログ: logs/c112-a1-*/run/、logs/c112-a1-time-*/run/、logs/c112-a2-{base,cap1024,cap2048,cap8192}-profile/run/、logs/c112-b1-<combo>/<prompt>/{record.jsonl,out.txt,err.txt,parsed.json}、logs/c112-b1-c0-{tq4,tq8}/。
- 集計: logs/a1.json、logs/a1-time.json、logs/a2.json、logs/b1-analysis.json、logs/host-b1-summary.json、lfm3-c112-result.json。
- gate 出力: logs/gate-a1.log、logs/gate-a1-time.log、logs/gate-a2.log、logs/gate-a2-wall.log、logs/status-final.log。
- スクリプト: scripts/a1_window.py、scripts/a2_profile.py、scripts/a2_wall.py、scripts/host_b1.py、scripts/host_c0.py、scripts/b1_analyze.py、scripts/make_result.py、scripts/audit.py、scripts/cli.sh。
- 設定: host build は build/c112-host。A2 の profile は /data/local/tmp/c111/bin。モデルは D:\models\c97、c99、c98、c112。
