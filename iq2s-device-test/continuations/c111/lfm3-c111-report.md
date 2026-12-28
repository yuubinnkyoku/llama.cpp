# LFM3 c111 | 再起動後 A1 は band 外（3 窓）で A レーン停止、B は受理上限を確定

2026-12-29 JST、`codex/c111-q6-acceptance`、base `f47ac4510`（`codex/c110-matmul-floor` tip と同一）。
**A1 不成立（初回 22.10481 は band 下限割れ、時間帯介入 26.24494、AC 給電維持介入 92.38351）→ 規定により A レーン停止。A2/A3 は未実施。B0/B1/B2 は完了。**

## 判定

| lane | 判定 | 内容 |
|---|---|---|
| A1 | NOT_ESTABLISHED | 3 窓とも band 23.22-25.67 外（初回は速い側、介入 2 回は遅い側） |
| A2 | 未実施 | A1 不成立で A レーン停止。試行ターゲット 0 件 |
| A3 | 未実施 | A2 の実測なし。c107 参照値の感度試算のみ |
| B0 | DONE | 5 prompt・216 周期。jp_capital は 34/630・mean 1.8095238・SHA ea655d7a 完全一致 |
| B1 | DONE | top-16 oracle 受理上限 2.4352（5 prompt 加重）、木 M=34 2.2963、chain 2.0370 |
| B2 | NO-GO 材料 | GO 条件（実測 cycle <= 5 ms x 実測平均）は不成立。c107 cycle 44.2344 に対し oracle でも予算 12.18 ms（超過 32.06 ms） |

---

## A1 再起動後クリーン窓の再検証

端末: NX741J、`ro.serialno=324753221196`。`adb devices -l` は USB の `324753221196` が device、再起動後 `192.168.55.12:5555` は offline。全 adb 操作は `npu-gate with --project c111`、serial 明示。各窓で `ro.serialno=324753221196`、`ro.product.model=NX741J` を確認。

- 使用バイナリ: `/data/local/tmp/c109/diag1/bin`（c110 と同じ。logs/binaries.json の 11 ファイルと sha256 全一致）
- モデル: LFM3-1.7B-QAD-Q4_0.gguf `43a7d09a...`、draft LFM3-1.7B-DFlash2-Q4_0.gguf `21f902ad...`、prompt jp_capital `6f43509f...`
- C1 条件: `--spec-type draft-dflash2 --spec-draft-n-max 15`、temp 0、ctx 2048、NP 128、計測 env OFF、SW_LIMIT_PAGES=2097152。各窓 warm0/warm1 を除外し clean 1 本で判定。
- 全 9 本: rc=0、guarded 0、killed 0、SHA `ea655d7a7c0495c4d2f916461b35627829bc74a019809aaf6c25b380173a1e03`、34/630、19/42 drafts、mean 1.8095238（深さ 1-6 = 19/9/3/1/1/1）。

### 窓一覧（JST）

|窓|開始|uptime s|loadavg (1/5/15m)|tz0/tzmax mC|MemAvailable/SwapFree kB|AC|warm0|warm1|clean|D_g ms|cycle ms|C16|判定|
|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
|初回|04:07:07|1553.84|4.73 5.17 4.60|32600/33200|8581632/10505456|給電 90%|21.63442|22.48623|22.10481|11.94943|39.99917|1.59027|FAIL below|
|時間帯介入 1|04:12:34|1881.04|5.46 5.34 4.85|39600/39600|8851008/10012904|給電 90%|38.31922|41.50338|26.24494|13.80414|47.49083|1.90986|FAIL above|
|AC 給電維持介入 1|04:13:36|1943.24|6.49 5.74 5.02|48400/48800|8469764/10251020|給電 89%|23.17727|72.25584|92.38351|17.75026|167.17015|8.47132|FAIL above|

- 初回 clean は 22.10481 = band 下限 23.22 を 1.11519 ms 下回った（速い側の band 外）。時間帯介入は 25.67 を 0.57494 ms 上回り、AC 介入は 66.71351 ms 上回った。
- clean run の wrapper 記録:
  - 初回: cap0 3628800→3628800 (min 3628800, maxsample 3628800), tz0 51500, tzmax 62000, tzmaxmaxsample 102400, swap_delta 22801 pages, wall 5 s, peak_rss 313848 kB
  - 時間帯: cap0 3628800→2112000 (min 2112000, maxsample 3628800), tz0 61900, tzmax 64200, tzmaxmaxsample 84100, swap_delta 0
  - AC: cap0 883200→883200 (min/max 883200), tz0 44600, tzmax 45900, tzmaxmaxsample 57100, swap_delta 0
- cap0 は観測・記録のみ。書き換えなし。AC 給電は 3 窓とも true。放電状態での測定なし。アプリ kill なし。追加再起動なし。

### 再起動の効果

窓前 pre_env（c110 01:57:09 / c111 04:07:07）と clean 開始（run.txt start）の値:

|項目|c110 初回 (01:57)|c111 初回 (04:07)|
|---|---:|---:|
|pre_env uptime|462027.18 s (5.35 日)|1553.84 s (25.9 分)|
|pre_env loadavg 1m|6.87|4.73|
|pre_env MemAvailable|4917872 kB|8581632 kB|
|pre_env tz0 / tzmax|- / -|32600 / 33200 mC|
|clean 開始 uptime|462052.08 s|1574.06 s|
|clean 開始 tz0 / tzmax|51500 / 52900 mC|51500 / 62000 mC|
|clean 開始 MemAvailable|5314784 kB|9906176 kB|
|clean 開始 cap0|1785600 kHz|3628800 kHz|
|C1 ms/token|32.43961|22.10481|
|D_g ms|17.19162|11.94943|
|cycle ms|58.70025|39.99917|
|C16|2.35332|1.59027|

- uptime は 5.35 日 -> 25.9 分にリセット。pre_env loadavg 1m は 6.87 -> 4.73（再起動後の下限は約 4.8。04:06 の 10 s 計測は CPU idle 96.5%）。
- pre_env の温度は c111 が 32.6/33.2 C（c110 の pre_env 温度は gate log に無い）。clean 開始時点では tz0 は c110 と同じ 51500 に戻り、tzmax は 52900 -> 62000 と上がっていた。warm-up 2 本の間に tz0 が 32600 -> 51500 へ上がった。pre_env の低温は clean 開始時には残っていない。
- cap0 は 1785600 -> 3628800 kHz（2.03x）。C1 は 32.43961 -> 22.10481（-31.86%）。

再起動は uptime・pre_env load・温度・cap0・C1 を大きく変えた。ただし C1 22.10481 は凍結 band 23.22-25.67 の下に外れた。その後 5 分で 26.24494、さらに直後に 92.38351 と悪化し、clean 中に cap0 が 3628800 -> 2112000 -> 883200 と下がった。c110 で AC 切断時に観測した 883200 と同じ状態が、AC 給電のままでも起きた（原因は特定していない）。再起動の効果は一時的だった。

### 介入の記録

1. 時間帯介入 1 回: 初回終了 04:07:34 から約 5 分空け、04:12:39 に warm0 開始。warm0+warm1+clean を記録（logs/a1-time.json、logs/c111-a1-time-*）。
2. AC 給電維持介入 1 回: 04:13:40 開始。pre/post の `dumpsys battery` で AC powered true、電源の変更なし。warm0+warm1+clean を記録（logs/a1-ac.json、logs/c111-a1-ac-*）。

これで許可された介入 2 種を各 1 回消化したため、A レーンは停止した。追加の再起動・cap0 操作・アプリ停止は実施していない。

### 環境記録（主要ホルダー・メモリ）

- 初回 pre: MemAvailable 8581632 kB、SwapFree 10505456 kB、pswpout 727314。RSS 上位 (kB): system_server 764772、com.google.android.gms 584188、com.android.systemui 438592、com.google.android.apps.photos 391876、com.google.android.gms 383596、app.alextran.immich 350708。
- 時間帯 pre: MemAvailable 8851008、SwapFree 10012904、pswpout 1249949。RSS 上位: system_server 808512、com.twitter.android.piko 664360、com.google.android.gms 550368、com.android.systemui 458256、com.google.android.calendar 372480。
- AC pre: MemAvailable 8469764、SwapFree 10251020、pswpout 1266939。RSS 上位: system_server 801796、com.twitter.android.piko 766132、com.google.android.gms 530440、com.google.android.googlequicksearchbox:search 468416、com.android.systemui 427468。
- 全窓の raw pre/post env は logs/c111-a1*-pre-env.txt、logs/c111-a1-ac-post-env.txt。窓前後のスナップショットは logs/c111-a1-probe*.log。

### gate status

```
== NPU gate status 2026-12-29 04:18:50 ==
lock:   free
token:  (none)
mem:    MemAvailable=7 GB (8368564 kB)
```

このほか 03:48:12 に lock free / MemAvailable=7539388 kB、04:12:02 に lock free / MemAvailable=9934000 kB を確認。logs/status-final.log。

## A2 q6_K head N chunk 上限緩和: 未実施

A1 不成立で A レーン停止のため、A2 の profile/clean 測定は実施していない。したがって q6 head の before/after、op sum delta、C1 clean band 判定、C16/cycle/t/s の更新はない。試行ターゲット 0 件。

参考（準備のみ、測定なし）: 次の env-gated 変更を c111 ビルドに含めてビルド・deploy したが、q6 cap env は設定せず B0 記録にだけ使った。A2 の数値は取得していない。
- `htp/matmul-ops.h` の pipeline かつ min_par_nc<=512 の 512 列 cap を、wtype=Q6_K, k=2048, n_total=128000, m_for_cost=16 の単独 Q6_K token_embd head かつ `GGML_HEXAGON_C111_Q6_NC_CAP` 指定時だけ上書き（既定は 512 のまま）。
- `htp-kparams.cpp` に `GGML_HEXAGON_C111_Q6_LOG` 指定時の選択値ログ (m_chunk/n_chunk/vtcm)。

## A3 200 t/s 検算: 未実施（c107 参照の感度試算のみ）

A2 後の op sum/C16/cycle は更新されていない。以下は c107 の凍結参照 cycle 44.2344 ms と B1 の受理上限を使った感度試算で、c111 の実測ではない。

|受理水準|mean|予算 cycle=5xmean ms|c107 cycle 換算 t/s|超過 ms|
|---|---:|---:|---:|---:|
|実測 chain (jp_capital)|1.8095|9.05|40.91|35.19|
|B1 top-16 oracle (5 prompt 加重)|2.4352|12.18|55.05|32.06|
|B1 木 M=34 (加重)|2.2963|11.48|51.91|32.75|
|Galaxy sampling|5.37|26.85|121.40|17.38|
|Galaxy greedy|6.46|32.30|146.04|11.93|

- 「27 ms 予算」(mean 5.4 のとき) との差: c107 cycle 44.2344 は 17.2344 ms 超過。oracle mean 2.4352 なら予算 12.176 ms で 32.06 ms 超過。
- D レーンに残るギャップ: c107 verify wall = cycle - D = 44.2344 - 13.6014 = 30.633 ms。oracle mean での 200 t/s 予算 12.176 ms は D 単独 13.6014 ms よりも小さい（D を 0 にしても 30.633 ms で 18.46 ms 超過）。c110 の 69 GB/s op-sum 感度値 20.977 ms を D=0 と仮定しても 12.176 ms を 16.8 ms 上回る。D レーンだけでは埋まらない。
- 受理改善だけで 200 t/s に届くという前提は使わない（c110 の確定を維持）。

## B0 記録 run（診断・env-gated・band 不問）

- 記録コード: `common/speculative.cpp` の dflash2 draft で `GGML_C111_RECORD_PATH` 指定時だけ JSONL を追記。1 周期の d レコード = anchor, pos0, k=16, nd=15, cand[15][16], score[15][16][16], draft[15]。`tools/server/server-context.cpp` の accept で a レコード = seq, pos0, anchor, n_draft, accepted[]（target の実トークン列）。既定（env なし）は従来と同一。
- ビルド: c111 build（deploy 11 ファイル sha256 一致、logs/deploy.json）。q6 cap env は未指定（512 のまま）。
- 確認: 診断 env を付けた jp_capital は SHA `ea655d7a...`、34/630、19/42 drafts、mean 1.8095238 で C1 と完全一致。記録の chain 再構成（score から argmax をたどる）は 216/216 周期で draft と一致、chain の受理数は 216/216 で実測 accepted と一致。記録の正しさを確認。
- 5 prompt・216 周期。全 run rc=0、guarded 0、killed 0。生ログ logs/c111-b0-<prompt>/run/、記録 logs/c111-b0-<prompt>/record.jsonl。

|prompt|cycles|accepted drafts|mean acc|gen tokens|record lines|
|---|---:|---:|---:|---:|---:|
|jp_capital (既存)|42|34|1.8095|76|84|
|en_capital|27|32|2.1852|59|54|
|math|24|58|3.4167|82|48|
|en_free|72|55|1.7639|127|144|
|jp_short|51|45|1.8824|96|102|
|合計|216|224|2.0370|440|432|

- jp_capital の分布: 深さ 1-6 の生存 19/9/3/1/1/1（exact: 0 が 23、1 が 10、2 が 6、3 が 2、6 が 1）。c110 の 34/630・mean 1.8095238 と一致。
- B0 の eval 時間は性能比較に使わない（この時点は熱制限下、例: jp_capital 117.51 ms/token）。

## B1 PC 解析・受理上限

方法:
- 各 anchor i の target continuation を T_i = concat(accepted[i:]) とする（生成終端まで）。
- chain: 記録した greedy draft と T_i の最長一致プレフィックス。
- 木: 16x16 遷移 score の行ごと条件付き log-softmax だけで best-first 木を作る（lfm3-metal df2_tree 2ac2333b と同じ。ただし fork の格子には top-16 質量 cm がないので足さない）。root は anchor、ノード予算 N=M-1（M=16/32/34/35/64）、深さ上限 15。受理 = T_i が root から木のパスとして続く最長深さ。
- oracle: T_i[d-1] が深さ d の top-16 候補 cand[d-1] に連続して入る最長 d。predecessor に依らない候補集合での上限。
- 平均 = 1 + sum_d (# survival d) / cycles（c110 B1 の式）。

### 結果（mean accepted length）

|prompt|cycles|chain|木 M16|木 M32|木 M34|木 M35|木 M64|top-16 oracle|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|jp_capital|42|1.8095|2.0000|2.1190|2.1190|2.1190|2.2143|2.2381|
|en_capital|27|2.1852|2.2222|2.2593|2.2593|2.2593|2.2593|2.2963|
|math|24|3.4167|3.4583|3.5000|3.5000|3.5000|3.5833|3.7500|
|en_free|72|1.7639|1.9583|2.0000|2.0000|2.0000|2.0833|2.1667|
|jp_short|51|1.8824|2.2745|2.3137|2.3137|2.3137|2.3725|2.4314|
|全 5 prompt 加重|216|2.0370|2.2407|2.2963|2.2963|2.2963|2.3657|2.4352|

jp_capital の深さ別生存（件数）:

|d|1|2|3|4|5|6|7|mean|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|chain|19|9|3|1|1|1|0|1.8095|
|木 M16|22|12|4|2|1|1|0|2.0000|
|木 M34|22|12|6|3|3|1|0|2.1190|
|木 M64|22|12|6|4|4|3|0|2.2143|
|oracle|22|12|6|4|4|3|1|2.2381|

- 終端打切り: T_i の長さが d 未満の cycle 数（jp_capital）は d=2 で 1、d=3 で 2、d=4 で 2、d=5 で 3、d=6 で 3、d=15 で 9。生存率は c110 の式どおり全 cycle を分母にした（打切りは未達として 0）。打切りを除いた分母では jp_capital oracle は 2.2716、木 M34 は 2.1441、chain は 1.8232。全 prompt の censored 件数は lfm3-c111-result.json の B1 に記録。
- 木化で次の anchor が変わるため、固定 anchor の評価はスクリーニングに限る。記録済み anchor 上で木の受理に従って次 anchor をたどる screening replay は、次の anchor の格子が記録に無い時点で停止した（jp_capital: M34 は 36 周期、M64 は 18 周期で欠落。他 prompt も同様）。完全な動的再生は c112 実装後でなければできない。
- 全開始位置 = 記録した 216 anchor すべて（5 prompt）を同じ位置で chain/木/oracle 比較した。プロンプト間のばらつきは oracle で 2.1667 (en_free) から 3.7500 (math)。

### Galaxy 5.37 / 6.46 との対比

- Galaxy S26 Ultra は木 34 行・epoch 7・sampling 5.37 / greedy 6.46（別量子化、2320 prompts、温度 0.1 top-k 50 等）。
- こちらの QAD-Q4_0・epoch 不明 draft の top-16 oracle 上限は加重 2.4352（prompt 別 2.1667-3.7500）。木 M34 は 2.2963、M64 でも 2.3657、chain は 2.0370。
- 5.37/6.46 はこの候補集合・この量子化・この prompt 群では oracle でも届かない。Galaxy の数値はそのまま到達保証ではない（量子化・epoch・prompt が違う）。

## B2 木実装 GO/NO-GO 材料（提案のみ）

### GO 条件の検算

GO 条件: 正しさ + 実測 cycle <= 5 ms x 実測平均。
- oracle mean 2.4352 でも cycle <= 12.176 ms が必要。c107 の実測参照 cycle 44.2344 は 32.06 ms 超過（木 M34 mean 2.2963 なら 11.481 ms 必要で 32.75 ms 超過）。
- Galaxy greedy 6.46 を仮置きしても 32.30 ms 予算に対し 44.2344 は 11.93 ms 超過。
- c107 の内訳: verify wall 30.633 ms (C16 1.7367 x T 17.6383)、D 13.6014 ms。oracle 予算 12.176 ms は D 単独より小さい。D=0 と 69 GB/s op-sum 感度値 20.977 ms を仮定してもまだ 16.8 ms 足りない。
- 結論: 現時点の実測では **NO-GO**（受理上限を木で全部取っても 200 t/s に届かない。cycle 側と D 側の別の改善が必要）。正しさは未検証。

### 実装コスト見積

- df2_tree: best-first（条件付き log-softmax 累積、最大ヒープ、深さ上限 15、node 予算 N=M-1）。host 側 200 行程度 + テスト。lattice は 1 周期 15x16 ID + 15x16x16 score（B0 記録済み）。
- 最大障害: shortconv 連続窓の独立窓化。src/models/lfm-base.cpp:44-58 の連続窓は隣の兄弟を読む。行ごとの過去入力を親リンクで gather し、不足を prefix の cache_r で埋め、同じ順序の SSM_CONV を独立窓で行う必要がある。HTP 側は新しい gather + windowed SSM_CONV 経路（kparams + kernel）が要る。見積 300-500 行 + 最小グラフ検証。これが最大のコスト。
- M 行 rollback fast-path: htp/set-rows-ops.c:284-349 は 2-64 行、F32/F32、I32、全単射（permutation）を要求。16 固定ではないので M 行退避の拡張は不要見込み。
- D 増分: 木選択 + 親/深さ/祖先 bitset の管理。
- verify 増分: logits は M 16 -> 34 で +9,216,000 B (128000 x 18 x 4)。M<=64 は W8A8 の 1 M タイルに収まるが、attention/conv の行数と logits DMA は増える。

### 参照の数値規約（所有者と先に固定する提案）

1. chain 退化ゲート: 木を 1 本鎖にしたモードで現行 C1 と完全一致（SHA ea655d7a、34/630、mean 1.8095238）。木の配管が数値を変えないことを示す。
2. 木化で batch-M の verify は加算順が変わり SHA が変わる前提。新しい参照を凍結する: 固定 5 prompt、temp 0、ctx 2048、n_max 15。各 node の target logits の argmax を、同じ prefix の単行 decode の argmax と比較し、採択/棄却の全判断で token が一致することを正しさとする。logits の許容差と tie-break（最小 token id）を先に決める。
3. 決定的再現: 同じ入力の 2 回実行で受理列と SHA が一致。
4. オフライン再現: B1 の df2_tree シミュレータ（条件付き softmax）が、同じ lattice からオンライン木の選択 node を再現する。
5. SHA が変わるので、実装後に新しい参照 SHA/受理列を凍結し、所有者承認後に性能測定へ進む。

---

## 逸脱・未実施の自己申告

- A1 band 不成立で A レーンを停止した。A2/A3 は未実施（試行ターゲット 0）。A2 の env-gated コードとビルドは準備したが、測定はしていない。q6 cap env は未設定のまま B0 にのみ同じビルドを使った。
- A2/A3 の数値は取得していない。c107/c110 の値は参照として明示した。
- 追加の再起動、cap0 の書き換え、アプリ kill、放電での測定、コードの remote push、PR は実施していない。
- 介入は時間帯 1 回・AC 給電維持 1 回のみ。無介入の再ロールはしていない。

## 再現

```
cd iq2s-device-test/continuations/c111
NPU_ADB_SERIAL=324753221196 bash /d/npu-gate/gate.sh with --project c111 -- <python> scripts/a1_window.py time
NPU_ADB_SERIAL=324753221196 bash /d/npu-gate/gate.sh with --project c111 -- <python> scripts/a1_window.py ac
NPU_ADB_SERIAL=324753221196 bash /d/npu-gate/gate.sh with --project c111 -- <python> scripts/deploy.py
NPU_ADB_SERIAL=324753221196 bash /d/npu-gate/gate.sh with --project c111 -- <python> scripts/b0.py
<python> scripts/b1_analyze.py
<python> scripts/make_result.py
```

- 生ログ: logs/c111-a1-{warm0,warm1,clean}/run/、logs/c111-a1-time-*/run/、logs/c111-a1-ac-*/run/、logs/c111-b0-*/run/。
- 集計: logs/a1.json、logs/a1-time.json、logs/a1-ac.json、logs/b0.json、logs/b1-analysis.json、lfm3-c111-result.json。
- gate 出力: logs/gate-a1.log、logs/gate-a1-time.log、logs/gate-a1-ac.log、logs/gate-deploy.log、logs/gate-b0.log、logs/status-final.log。（gate-a1.log は実行時 console 出力の写し。cleanup で一度消えたため transcript から復元した。）
- ビルド manifest: logs/deploy.json。c111 build = c111-device（llama-cli + libggml-htp-v81.so + .so 群の 11 ファイル）。
