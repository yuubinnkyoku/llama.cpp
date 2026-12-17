# Phase 89: TQ1_0 tiled 実機検証 (実機セッション・npu-gate 運用)

作業日: 2026-12-17 16:14-18:22 (JST)。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c88` (branch `codex/c88-tq10-tiled`)。
端末: NX741J (Snapdragon 8 Elite, HTP v81), adb serial `324753221196` (USB)。

## 0. 判定サマリ

| 目標 | 判定 | 要点 |
| --- | --- | --- |
| 0 事前準備 | **PASS** | build 同一性・GGUF 形状監査・6,163,839,520 B の push (sha 一致、190 s) まで完了 |
| 1 tbo 数値ゲート | **PASS** | **41/41 tests passed, 2/2 backends passed**。拒否は既知の `bs=[3,2]` 7 件のみ |
| 2 速度 | **PASS (数値あり)** | tbo perf 3 形状 x 2 型、Loyal pp512 7.12 t/s / tg128 3.72 t/s (3 run median, ngl 44)、repack 12.5-17.4 s |
| 3 RAM・熱 | **PARTIAL** | RSS/MemAvailable は取得。温度は取得スクリプトの不具合で per-run 値が無効 (詳細 §5) |
| 4 報告 | 本報告書 | |

最重要: **HVX イントリンシックの意味論は実機で正しい。** TQ1_0 tiled は 41 形状すべてで CPU 参照と一致した。速度は decode で Q4_0 の 2.26 倍、prefill は HMX 非対応のため Q4_0 の 1/46。

## 1. セッションの記録

| 時刻 | 出来事 |
| --- | --- |
| 16:14 | 指示書受領。端末は未接続 (USB なし、LAN 不在、Tailscale offline) |
| 16:16-16:49 | ホスト側の準備と検証 (§2)。端末復帰待ちは 16:49 で打ち切り |
| 16:50 | オーナーが無線で接続 (`192.168.55.28:5555`)。probe 成功: MemTotal 15,600,624 kB, /data 空き 27 GB, モデル未配置 |
| 16:53-17:28 | 無線 push を開始したが 1.13 MB/s (残 50 分) で中断 |
| 17:29 | **有線に切替**。`adb disconnect` で無線を落とし、USB のみにする |
| 17:33 | USB で push やり直し: 31.1 MB/s、**190 秒**、device 側 sha256 一致 |
| 17:36 | tbo 数値ゲート: **41/41 PASS** |
| 17:43 | tbo perf: 6 ケース (tq1_0 / q4_0 x 3 形状) |
| 17:45-17:49 | Loyal bench 第 1 試行。cleanup が force-stop を実行したため**オーナー指示で中断** (§5.1) |
| 17:52-18:16 | cleanup を「何も殺さない」に変更して再実行: a1-a3, b(r=3), e1 |
| 18:17-18:21 | ログレベルを上げた L2/e2 (repack 時間・splits・profile) |
| 18:21 | 追加 bench (a4/a5) を開始したが、USB が外れて `device not found`。以降は測定不能 |

ゲートは全操作を `bash /d/npu-gate/gate.sh with --project tq1_0 -- ...` 経由で実行し、毎回終了コードを確認した。
第 1 試行を中断した際、pwsh ジョブの kill では bash の子プロセスが残り、端末側の `llama-bench` が動き続けて MemAvailable が 2 GB まで落ちた。ホストの bash ツリーと端末側プロセスを落として復旧し、残ったロックとトークンを `release --yes` / `token clear` で掃除した (旧保持者の死亡は heartbeat の停止で確認)。

測定中の gate status (抜粋):

```
== NPU gate status 2026-12-17 18:16:32 ==
lock:   HELD project=tq1_0 pid=1727 since=2026-12-17 17:52:21 age=1s src=heartbeat
token:  tq1_0 pid=1727 at=2026-12-17 17:52:21
mem:    MemAvailable=10 GB (10537360 kB)
```

## 2. 事前準備 (ホスト側)

- build `build/r89` は HEAD `4a7880ff6` + 計測用 1 行ログ `d8f158195` で増分ビルド済み。DSP ライブラリに `tiled_vec_dot_tq1_0_32x1/32x2` のシンボルを確認
- GGUF 監査: TQ1_0 400 本、**ne0 は全て 256 の倍数**、テンソル 5.7302 GiB -> tiled 6.7922 GiB (+22.22%)、**block_count 65**
- モデルは 31.1 MB/s / 190 s で push、device 側 sha256 = `fd6c4ab8...ec079` (ローカルと一致)
- `test-backend-ops support` で tq1_0 の 48 ケース (41 SUPPORTED / 7 `bs=[3,2]`) を事前確認

## 3. 目標1: tbo 数値ゲート (PASS)

`test-backend-ops test -o MUL_MAT -b HTP0 -p 'type_a=tq1_0,'`:

```
  41/41 tests passed
2/2 backends passed
```

拒否 7 件は全て `m=64,n=*,k=256,bs=[3,2]` で、Phase 88 の host stub 判定と一致 (全 tiled 型共通の batched 拒否)。

**これで未検証だった 2 つのうち「HVX イントリンシックの意味論」が解消した。** Phase 88 が host で確認できなかった `vrmpyacc` / `vsub` / `unpack_q3_k_low2` の実機挙動、活性 Q8_0 タイルの並び、d の適用位置は、41 形状すべてで CPU 参照と一致したことで同時に裏付けられた (内訳の切り分けは不要になった)。MUL_MAT_ID は指示書どおり未実施。

## 4. 目標2: 速度

### 4.1 tbo perf (HTP0, m=4096, k=14336)

perf モードは eval とは別のケース一覧 (`for bs in {1,2,3,4,5,8,512}`) を使うため、形状はそこから選んだ。

| 形状 | tq1_0 us/run | tq1_0 GFLOPS | q4_0 us/run | q4_0 GFLOPS | 比 |
| --- | ---: | ---: | ---: | ---: | --- |
| m=4096, n=1, k=14336 (decode) | **221.71** | 529.70 | 501.34 | 234.25 | **tq1_0 が 2.26 倍速い** |
| m=4096, n=8, k=14336 | 1067.79 | 879.88 | 702.75 | 1335.0 | tq1_0 が 1.52 倍遅い |
| m=4096, n=512, k=14336 (prefill) | 71566.79 | 840.19 | **1549.48** | **38810** | tq1_0 が 46.2 倍遅い |

- n=1 は重み帯域律速。TQ1_0 は 256 列あたり 54 B で Q4_0 の 144 B より軽いため、帯域で 2.26 倍勝つ
- n=8 は両者 HVX。128 MAC あたり 4 命令 (TQ1_0) vs 約 2 命令 (Q4_0) で **1.52 倍遅い**。Phase 88 の概算「1.3 倍前後遅い」はほぼ当たり
- n=512 の q4_0 は **HMX w8a8** に落ちる (38.8 TFLOPS は HVX では出ない)。TQ1_0 は `htp_matmul_is_hmx_eligible` で除外済みなので HVX のまま 840 GFLOPS。**この 46 倍が Phase 90 の主題**

### 4.2 Loyal 6GB (ngl 44, pp512 / tg128)

| run | pp512 t/s | tg128 t/s | wall s | 備考 |
| --- | ---: | ---: | ---: | --- |
| a1 | 7.22 | 3.77 | 184 | 単発プロセス |
| a2 | 7.12 | 3.72 | 199 | 単発プロセス |
| a3 | 5.95 | 3.10 | 237 | 単発プロセス (低下) |
| b (r=3) | 5.39 ± 0.44 | 1.54 ± 0.26 | 667 | 1 プロセス 3 rep |
| **median (a1-a3)** | **7.12** | **3.72** | - | 指示書の 3 run ロビン |

- ばらつきが大きい。a1 -> b で pp 7.22 -> 5.39、tg 3.77 -> 1.54。b は 11 分連続負荷で、熱か、オーナーのアプリ併用によるメモリ圧が疑わしいが、**温度を正しく取れていない (§5.2) ため因果は未確定**
- tg 1.54 は Phase 87 の CPU ベースライン (1.57) とほぼ同じ。**「3 rep を 1 プロセスで回す」条件では HTP の利点が消える**という結果で、マシン条件の記録なしに速度を主張してはいけないことの実例

### 4.3 load / repack (初回のみの費用)

`rt-repack total` は本 Phase で追加した 1 行ログ。repack は context 生成中の graph reserve で走る。

| run | wall s | perf "load time" ms | repack s | repack 本数 | repack bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| L1 (ログ無効) | 41 | 30,138 | - | - | - |
| L2 #1 | 27 | 23,400 | **15.672** | 327 | 3,947,393,024 |
| L2 #2 | 24 | 20,517 | **13.371** | 327 | 3,947,393,024 |
| e2 #1 | - | 27,501 | **17.427** | 327 | 3,947,393,024 |
| e2 #2 | - | 19,096 | **12.472** | 327 | 3,947,393,024 |

- 400 本の TQ1_0 のうち **327 本 / 3.947 GB** が repack 対象 (ngl 44 で HTP に載る分)。tile 化後は 4.82 GB
- repack は **12.5-17.4 s** (中央値 14.5 s)。3.95 GB を読み 4.82 GB を書くので実効 600 MB/s 前後のメモリ帯域
- perf "load time" は context 生成時間で、その 6-7 割が repack。model ファイルのロードはログのタイムスタンプから 4-7 s
- **合計 24-27 s が初回だけの上乗せ**。2 回目以降のプロセスでも同じ 12-17 s がかかる (キャッシュ無し)

### 4.4 splits と profile

- `graph: nodes = 4090, splits = 178` (ngl 44)。指示書の「TQ1_0 matmul 6 本 x 64 層」に対応する数値ではない。178 は llama スケジューラのセグメント数 (CPU/HTP の境界で分割) で、4090 ノード / 178 = 平均 23 ノード/分割
- profile (`GGML_HEXAGON_PROFILE=1`): 13 トークン (pp 10 + eval 3) の 1 プロセスで **tq1_0 の profile-op が 840 本、合計 714-752 ms**。1 実行あたり約 210 本で、`MUL_MAT_NX` (ffn_gate と ffn_up の融合) が tq1_0 x tq1_0 として出ている
- 出力ヘッドは `MUL_MAT ... q3_K`、埋め込みは q2_K。TQ1_0 以外の層は従来経路

## 5. 目標3: RAM・熱

### 5.1 RAM

| 項目 | 値 |
| --- | --- |
| 端末 MemTotal | 15,600,624 kB (14.88 GiB) / SwapTotal 12,582,908 kB |
| 測定中の MemAvailable | 9.5-10.6 GB |
| SwapFree | 10.3-11.3 GB (測定中はほぼ減らない) |
| llama-bench の peak RSS (VmHWM) | 2.85 GB |
| OOM / kill | 無し |

RSS が 2.85 GB なのは、重みが mmap と HTP 共有バッファ側にあり、RSS に載らないため。MemAvailable が 10 GB 残っているので、**ngl 44 はメモリ的には余裕があり、65 まで上げられる可能性がある** (HTP 側の vmem 制約は未検証)。Phase 90 の最初に試す価値がある。

### 5.2 熱 (PARTIAL)

- tbo 中の詳細ダンプ: 測定中 thermal_zone0-54 は 44.4-59.3 C、終了後 42.4-51.9 C
- **per-run の tzmax 列は無効**。私の `tz()` が zone55/56 の固定値 105000 (= 105 C、体温ではない) を拾っていた。`seq 0 54` に直したが、修正後の run は USB 切断で実行できなかった
- したがって「a3/b の低下が熱起因か」は**未確定**。夜間窓で再測し、`tz()` 修正版で温度と並記する必要がある

### 5.3 測定手順で判明したこと (次回に効く)

1. `llama-cli` はこの branch では**サーバ裏付けの新しい CLI** で `-no-cnv` を受け付けない。`llama-completion` (tools/completion) を使う。perf サマリ (load time/prompt eval/eval) はこちらが出す
2. **`-v` が無いと ggml-hex の INFO/DEBUG 行が落ちる**。repack 合計・splits・profile-op は `-v` 付きで取る。ただし `-v` は 1 トークンあたりのログが膨大で速度が 1 桁落ちるので、速度測定と分離する
3. tbo の perf は eval と別のケース一覧。`-p` の regex は `type_a=tq1_0,type_b=f32,m=4096,n=1,k=14336,` の形
4. **force-stop は禁止** (オーナー指示 2026-12-17)。`p89_cleanup.sh` から force-stop を撤去し、`am kill-all` も既定 off にした。以後の測定はアプリを殺さずに実行する

## 6. CPU ベースラインとの対比 (Phase 87: pp512 3.60 t/s, tg128 1.57 t/s, 4 スレッド)

| 指標 | CPU (Phase 87) | HTP TQ1_0 (本 Phase, median) | 倍率 |
| --- | ---: | ---: | --- |
| pp512 t/s | 3.60 | **7.12** | 1.98x |
| tg128 t/s | 1.57 | **3.72** | 2.37x |

ngl 44 は 65 層の 68%。CPU 側に残る 21 層が上限を決めている。仮に HTP 部分だけなら pp 約 15 t/s / tg 約 11 t/s の見込み (実測の逆算)。

## 7. Phase 90 候補

1. **HMX w8a8 (第一候補)**: n=512 で q4_0 38.8 TFLOPS vs TQ1_0 840 GFLOPS = 46 倍差。prefill の律速はここ。`rescale_tq1_0_weight_superblock` を足して `htp_matmul_is_hmx_eligible` の除外を外す
2. **ngl を上げる (即効・低リスク)**: MemAvailable が 10 GB 残るので 65 まで試す。pp/tg がそのまま伸びる可能性が高い
3. **熱と速度の相関を取り直す**: `tz()` 修正版で夜間窓に a1-a3 を再測。b (r=3) の tg 1.54 が熱起因かメモリ起因かを切り分ける
4. f16 dequant 経路は第二候補 (w8a8 が入らない場合)

## 8. 問題点・インシデント

1. **cleanup が force-stop を実行した** (17:45)。オーナーの「フォアグラウンドのアプリを殺すな」指示を受け、force-stop を全撤去。第 1 試行の結果は破棄し、再実行した
2. 中断時に zsh/pwsh のジョブ kill が bash 子プロセスに届かず、端末側 `llama-bench` が残って MemAvailable 2 GB まで低下。ホスト bash ツリー + 端末プロセスを明示的に落として復旧。ゲートのロック/トークンも掃除した
3. 無線 adb は 1.13 MB/s で 6 GB に 50 分かかる。**有線必須** (31.1 MB/s、190 s)
4. `p89_bench1.sh` の温度関数にバグ (zone55/56 の 105000 を最大値として拾う)。修正済みだが未検証
5. USB が 18:21 に抜け、a4/a5 と熱の再測は未実施

## 9. 質問

1. 熱の再測と ngl 65 の試行を夜間窓でやってよいか (端末を再度つないでもらう必要がある)
2. b (r=3) の tg 1.54 t/s を「同一条件の再現」と扱うか、破棄して単発 3 run の median だけを採用するか
3. Phase 90 の第一候補を HMX w8a8 で確定してよいか (46 倍差の解消が最優先と判断)

## 10. 成果物

| 物 | 場所 |
| --- | --- |
| 計測 script | `iq2s-device-test/continuations/c89/` (`p89_probe.sh`, `p89_push.sh`, `p89_info.sh`, `p89_cleanup.sh`, `p89_tbo.sh`, `p89_bench.sh`, `p89_bench1.sh`, `p89_load.sh`, `p89_evid.sh`, `p89_short.sh`, `p89_diag.sh`) |
| GGUF 監査 | `p89_gguf_shapes.py` |
| 計測用 1 行ログ | `ggml/src/ggml-hexagon/ggml-hexagon.cpp` (commit `d8f158195`) |
| 生ログ | `logs/` (git 管理外) |
| 本報告書 | このファイル |

ブランチ `codex/c88-tq10-tiled` の構成:

- 機能コミット `6b5f33c44` (Phase 88 の tiled kernel)
- 計測用 1 行ログ `d8f158195`
- その次が本報告書と c89 の script 一式
