# Phase 89: TQ1_0 tiled 実機検証 (実機セッション・npu-gate 運用)

作業日: 2026-12-17 16:14 - 2026-12-18 01:56 (JST)。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c88` (branch `codex/c88-tq10-tiled`)。
端末: NX741J (Snapdragon 8 Elite, HTP v81)。ngl 44 は指令どおり、ngl 65 は夜間窓の追加検証。

## 0. 判定サマリ

| 目標 | 判定 | 要点 |
| --- | --- | --- |
| 0 事前準備 | **PASS** | build 同一性、GGUF 形状監査、6,163,839,520 B の push (sha 一致) |
| 1 tbo 数値ゲート | **PASS** | **41/41 tests passed, 2/2 backends passed**。HVX イントリンシックは実機で正しい |
| 2 速度 | **PASS** | tbo perf 3 形状、Loyal pp512 7.12 / tg128 3.72 (ngl 44, 3 run median, フルクロック時)。**ngl 65 は pp 13.2-14.6** |
| 3 RAM・熱 | **PASS** | peak RSS、MemAvailable、tz0 を per-run で取得。**CPU ガバナ上限 (scaling_max_freq) が速度の支配因子**と判明 |
| 4 報告 | 本報告書 | |

最重要の 2 点:

1. **TQ1_0 tiled の数値は実機で正しい** (41 形状すべて CPU 参照と一致)。
2. **ngl 65 (全 65 層を HTP) が ngl 44 より明確に速く、メモリも 1/4**。同一スロットル条件下で pp512 4.46 -> 13.38 t/s、peak RSS 2.59 -> 0.63 GB。OOM 無し。

## 1. セッションの記録

| 時刻 | 出来事 |
| --- | --- |
| 16:14-16:49 | 端末不在。ホスト側の準備と検証 (§2) |
| 16:50 | 無線で接続 (`192.168.55.28:5555`)。probe: MemTotal 15.6 GB, /data 空き 27 GB |
| 16:53-17:28 | 無線 push は 1.13 MB/s で中断 |
| 17:29-17:33 | **有線に切替**。31.1 MB/s / 190 秒で push、sha 一致 |
| 17:36 | tbo 数値ゲート **41/41 PASS** |
| 17:43 | tbo perf 6 ケース |
| 17:45-17:49 | Loyal bench 第 1 試行。cleanup の force-stop でオーナー指示により中断・破棄 |
| 17:52-18:16 | force-stop を撤去して再実行: a1-a3, b(r=3), e1 |
| 18:17-18:21 | L2/e2 で repack 時間・splits・profile を取得。18:21 に USB 切断 |
| 23:47 | 夜間窓。Tailscale 経由 (`100.108.106.81:5555`) で復帰を確認 |
| 23:53-00:05 | a6 を測定 (CPU 上限 1.11 GHz、tz0 51->62 C)。条件が違うため中断 |
| 00:32-00:49 | oasis がゲート保持。待機 |
| 00:49-01:06 | a6 (ngl 44) と c1 (ngl 65) の A/B。c1 で pp 13.38 を確認 |
| 01:06-01:31 | ab2 (a7/c2/a8/c3)。a7 が 24 分で終わらず打切り |
| 01:31-01:37 | c2 (ngl 65) |
| 01:45-01:56 | c3 (ngl 65) をクリーンな状態で再測 |

ゲートは全操作を `bash /d/npu-gate/gate.sh with --project tq1_0 -- ...` 経由で実行。停止した run のロック/トークンは、heartbeat の停止で保持者の死亡を確認してから `release --yes` / `token clear` で掃除した。

最後の測定を終えた時点のゲート (01:55:31 に解放、01:55:39 に次プロジェクト `inkling2-hexagon` が取得):

```
== NPU gate status 2026-12-18 01:45:26 ==
lock:   free
token:  (none)
mem:    MemAvailable=10 GB (10663300 kB)

== NPU gate status 2026-12-18 01:56:29 ==
lock:   HELD project=inkling2-hexagon pid=1637 since=2026-12-18 01:55:39 age=1s src=heartbeat
token:  inkling2-hexagon pid=1637 at=2026-12-18 01:55:39
mem:    MemAvailable=10 GB (11136264 kB)
```

## 2. 事前準備 (ホスト側)

- build `build/r89`: HEAD `4a7880ff6` + 計測用 1 行ログ `d8f158195`。DSP ライブラリに `tiled_vec_dot_tq1_0_32x1/32x2` のシンボルを確認
- GGUF 監査: TQ1_0 400 本、**ne0 は全て 256 の倍数**、テンソル 5.7302 GiB -> tiled 6.7922 GiB (+22.22%)、**block_count 65**
- モデル push: 31.1 MB/s / 190 s、device 側 sha256 = `fd6c4ab8...ec079` 一致

## 3. 目標1: tbo 数値ゲート (PASS)

```
  41/41 tests passed
2/2 backends passed
```

拒否 7 件は全て `m=64,n=*,k=256,bs=[3,2]` (全 tiled 型共通の batched 拒否、Phase 88 の host 判定と一致)。

**Phase 88 が host で確認できなかった `vrmpyacc` / `vsub` / `unpack_q3_k_low2` の意味論、活性 Q8_0 タイルの並び、d の適用位置は、41 形状すべてで CPU 参照と一致した。** 切り分けは不要になった。MUL_MAT_ID は指示書どおり未実施。

## 4. 目標2: 速度

### 4.1 tbo perf (HTP0, m=4096, k=14336)

| 形状 | tq1_0 us/run | tq1_0 GFLOPS | q4_0 us/run | q4_0 GFLOPS | 比 |
| --- | ---: | ---: | ---: | ---: | --- |
| n=1 (decode) | **221.71** | 529.70 | 501.34 | 234.25 | **tq1_0 が 2.26 倍速い** |
| n=8 | 1067.79 | 879.88 | 702.75 | 1335.0 | tq1_0 が 1.52 倍遅い |
| n=512 (prefill) | 71566.79 | 840.19 | **1549.48** | **38810** | tq1_0 が 46.2 倍遅い |

n=1 は重み帯域律速 (54 B/256 列 vs Q4_0 の 144 B) で TQ1_0 が勝つ。n=8 は両者 HVX で 1.52 倍遅い (128 MAC あたり 4 命令 vs 約 2 命令、Phase 88 の概算どおり)。n=512 の q4_0 は **HMX w8a8** (38.8 TFLOPS は HVX では出ない)。TQ1_0 は HMX 除外済みで HVX のまま 840 GFLOPS。**この 46 倍が構造的課題**。

### 4.2 Loyal 6GB: ngl 44 (指令の初期値)

| run | 終了時刻 | CPU 上限 | tz0 start->end | pp512 t/s | tg128 t/s | wall s | peak RSS |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| a1 | 17:57 | 3.63 GHz | - | 7.22 | 3.77 | 184 | 2.76 GB |
| a2 | 18:00 | 3.63 GHz | - | 7.12 | 3.72 | 199 | 2.86 GB |
| a3 | 18:04 | 3.63 GHz | - | 5.95 | 3.10 | 237 | 2.86 GB |
| **median a1-a3** | | | | **7.12** | **3.72** | | |
| b (r=3) | 18:15 | 低下中 | - | 5.39 ± 0.44 | 1.54 ± 0.26 | 667 | 2.27 GB |
| a6 | 00:59 | 1.11-1.55 GHz | 51 -> 62 C | 4.46 | 1.81 | 308 | 2.59 GB |
| a7 (打切り) | 01:31 | 0.88 GHz | 56 -> 46 C | 1.87 (pp のみ) | - | 1478 | 2.78 GB |

### 4.3 Loyal 6GB: ngl 65 (夜間窓の追加検証)

| run | 終了時刻 | CPU 上限 | tz0 start->end | pp512 t/s | tg128 t/s | wall s | peak RSS |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| c1 | 01:06 | 1.11-1.55 GHz | 58 -> 67 C | **13.38** | 3.54 | 156 | 0.63 GB |
| c2 | 01:39 | 0.88 GHz | 44 -> 45 C | **13.22** | 1.11 | 493 | 1.15 GB |
| c3 | 01:55 | 0.88 GHz | 39 -> 37 C | **14.62** | 1.13 | 541 | 0.64 GB |

ngl 65 の結論:

- **OOM しない**。peak RSS は 0.63-1.15 GB で、ngl 44 の 2.6-2.9 GB より**少ない** (CPU 側に残る層の重みコピーが消えるため)
- **pp512 は 13.2-14.6 t/s で安定**。条件 (CPU 上限 0.88-1.55 GHz、tz0 37-67 C) が大きく違っても値が動かない = HTP 律速。ngl 44 の同一条件 (4.46) の **3.0 倍**、ngl 44 の最良 (7.22) の **1.9 倍**
- **tg128 は 1.11-3.54 でばらつく**。これは CPU ガバナ上限と相関する (§4.4)

### 4.4 速度の支配因子は CPU ガバナ上限だった

`/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq` を run ごとに記録したところ:

| CPU 上限 | ngl 44 tg128 | ngl 65 tg128 |
| --- | ---: | ---: |
| 3.63 GHz (17:57-18:04) | 3.72-3.77 | - |
| 1.11-1.55 GHz (01:00-01:06) | 1.81 | 3.54 |
| 0.88 GHz (01:31-01:56) | - | 1.11-1.13 |

- **tg128 は CPU 側の毎トークン処理 (サンプリング、attention の糊、HTP 非対応 op) に律速され、CPU 上限にほぼ比例して落ちる**。ngl 65 でも同じ
- **b (r=3) の tg 1.54 はメモリではなく CPU スロットルで説明できる**。b は 11 分連続負荷の後半で、既に上限が下がっていた
- pp512 は ngl 65 では HTP 律速なので CPU 上限にほぼ依存しない (c1 13.38 / c3 14.62)
- 端末は 37 C まで冷えても上限 0.88 GHz のままだった。これは熱ではなく持続電力の予算制御と見られる。**温度保護には介入していない**

### 4.5 load / repack (初回のみ)

| run | wall s | perf "load time" ms | repack s | repack 本数 | repack bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| L1 (ログ無効) | 41 | 30,138 | - | - | - |
| L2 #1 | 27 | 23,400 | **15.672** | 327 | 3,947,393,024 |
| L2 #2 | 24 | 20,517 | **13.371** | 327 | 3,947,393,024 |
| e2 #1 | - | 27,501 | **17.427** | 327 | 3,947,393,024 |
| e2 #2 | - | 19,096 | **12.472** | 327 | 3,947,393,024 |

- 400 本のうち **327 本 / 3.947 GB** が repack 対象 (ngl 44)。tile 化後 4.82 GB
- repack は **12.5-17.4 s** (中央値 14.5 s、実効 600 MB/s 前後)
- perf "load time" (= context 生成) は 19-27 s で、その 6-7 割が repack。model ファイルのロードは 4-7 s
- **初回のみ 24-27 s の上乗せ**。プロセスを立て直すたびに同じ 12-17 s がかかる (キャッシュ機構は無い)

### 4.6 splits と profile

- `graph: nodes = 4090, splits = 178` (ngl 44)。指示書の「TQ1_0 matmul 6 本 x 64 層」に対応する数値ではない。178 は llama スケジューラのセグメント数 (CPU/HTP 境界での分割) で、4090 / 178 = 平均 23 ノード/分割
- profile: 13 トークン (pp 10 + eval 3) の 1 プロセスで **tq1_0 の profile-op が 840 本、合計 714-752 ms**。`MUL_MAT_NX` (ffn_gate + ffn_up 融合) が tq1_0 x tq1_0 として出る
- 出力ヘッドは q3_K、埋め込みは q2_K。TQ1_0 以外は従来経路

## 5. 目標3: RAM・熱

| 項目 | 値 |
| --- | --- |
| 端末 MemTotal | 15,600,624 kB (14.88 GiB) / SwapTotal 12,582,908 kB |
| 測定中の MemAvailable | 7.8-11.5 GB |
| peak RSS (VmHWM) | ngl 44: 2.27-2.86 GB / **ngl 65: 0.63-1.15 GB** |
| OOM / kill | 無し (ngl 65 を含む) |
| tz0 | 37-67 C。run 中に +10-12 C 上昇、冷却は 10-20 分 |
| CPU 上限 | 3.63 GHz (18:00) -> 1.11-1.55 (01:00) -> 0.88 (01:45)。37 C でも 0.88 GHz のまま |

温度は per-run で取得できた (tz0/tz1/tz2/tz7/tz8/tz9/tz90/tz91)。zone55/56 は固定値 105000 なので除外した。

## 6. CPU ベースラインとの対比 (Phase 87: pp512 3.60, tg128 1.57, 4 スレッド)

| 指標 | CPU | HTP ngl 44 (median, フルクロック) | HTP ngl 65 (実測範囲) | 倍率 (ngl 65 / CPU) |
| --- | ---: | ---: | ---: | --- |
| pp512 t/s | 3.60 | 7.12 | **13.22-14.62** | **3.7-4.1x** |
| tg128 t/s | 1.57 | 3.72 | 1.11-3.54 | 0.7-2.3x (CPU 上限依存) |

ngl 65 の pp は CPU の 3.7-4.1 倍で、これは CPU 上限 0.88 GHz でも達成している。tg は CPU 側処理に律速されるため、上限が 3.63 GHz に戻れば 5 t/s 前後が期待できる (推定、要再測)。

## 7. Phase 90 候補

1. **HMX w8a8 (第一候補、確定)**: n=512 で q4_0 38.8 TFLOPS vs TQ1_0 840 GFLOPS の 46 倍差は、ngl を上げても残る構造的課題。`rescale_tq1_0_weight_superblock` + `htp_matmul_is_hmx_eligible` の除外解除。pp の上限を 4 倍以上にできる可能性
2. **ngl 65 を既定にする (即効)**: 本 Phase で有効性を確認。pp 3 倍、RSS 1/4。ngl 44 を使う理由はもう無い
3. **CPU ガバナ上限を統制した再測**: 3.63 GHz の状態で ngl 65 の pp/tg を測る。tg の絶対値を確定させる
4. f16 dequant 経路は第二候補

## 8. 問題点・インシデント

1. **cleanup が force-stop を実行した** (17:45)。オーナー指示で撤去し、以後は `am kill-all` のみ (前面アプリは対象外)。第 1 試行の結果は破棄
2. ジョブ停止時に bash 子プロセスと端末側 llama-bench が残り、MemAvailable が 2 GB まで低下した。ホスト bash ツリー + 端末プロセスを明示的に落として復旧
3. 無線 adb は 1.13 MB/s。**6 GB の push は有線必須** (31.1 MB/s、190 s)
4. 端末が USB と無線の 2 経路で同時に見え、素の `adb` が `more than one device` で失敗した。script は `adb -s` で serial を固定する形に修正済み
5. 温度関数のバグ (zone55/56 の 105000 を最大値として拾う) を修正済み
6. CPU 上限が 0.88 GHz に張り付き、夜間窓でもフルクロックでの再測ができなかった。**速度の絶対値は CPU 上限とセットでしか意味を持たない**

## 9. 質問

1. ngl 65 を既定にしてよいか (メモリ・速度とも有利、OOM 無し)
2. CPU 上限が 0.88 GHz に張り付く原因 (持続電力予算か、充電状態か)。3.63 GHz での再測をどの条件で行うか
3. HMX w8a8 を Phase 90 の作業として開始してよいか

## 10. 成果物

| 物 | 場所 |
| --- | --- |
| 計測 script | `iq2s-device-test/continuations/c89/` (`p89_probe.sh`, `p89_push.sh`, `p89_info.sh`, `p89_cleanup.sh`, `p89_tbo.sh`, `p89_bench.sh`, `p89_bench1.sh`, `p89_load.sh`, `p89_evid.sh`, `p89_short.sh`, `p89_night.sh`, `p89_night_info.sh`, `p89_ready.sh`, `p89_diag.sh`) |
| GGUF 監査 | `p89_gguf_shapes.py` |
| 計測用 1 行ログ | `ggml/src/ggml-hexagon/ggml-hexagon.cpp` (commit `d8f158195`) |
| 生ログ | `logs/` (git 管理外) |

ブランチ `codex/c88-tq10-tiled`: 機能 `6b5f33c44`、計測ログ `d8f158195`、その次が本報告書と c89 の script 一式。
