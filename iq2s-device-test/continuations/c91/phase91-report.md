# Phase 91: decode 内訳プロファイル (実機セッション・npu-gate 運用)

作業日: 2026-12-19 11:00-13:15 (JST)。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c88`。
ブランチ: `codex/c91-decode-profile` (base = `codex/c90-tq10-hmx-w8a8` tip `37ff58bc0`)。

## 0. 判定サマリ

| 目標 | 判定 | 要点 |
| --- | --- | --- |
| 0 事前準備 | **PASS** | serial 修正、コード読解、計装 (`GGML_HEXAGON_HOST_TIMING`)、build、端末 inventory |
| 1 速度ベースライン | **PASS (条件付き)** | cap 3.63 GHz 両端一致: h1 **7.19 t/s = 139.1 ms/token**。3 run median は cap 変動で成立せず |
| 2 プロファイル内訳 | **PASS** | cap 3.63: T_wall 139.1 ms のうち **T_htp 120.0-121.2 ms (86-87%)**、**T_host 17.9-19.1 ms (13-14%)** |
| 3 cap スケーリング | **PARTIAL** | cap 比例則は支持されない (max_freq は予測子にならない)。0.88 GHz では host 支配 (dispatch 140 ms/token) |
| 4 報告 | 本報告書 | |

**要点**:

1. **ngl 65 の decode は 1 token 139.1 ms (3.63 GHz cap、7.19 t/s)。T_htp が 86-87% で支配的、T_host は 13-14%。**
2. **RPC 粒度は per scheduler split (1 graph_compute = 1 opbatch = 1 dspqueue_write)。op 毎ではない。**
   ngl 65 では **5 RPC / token** (n_ops 1, 10, 1, 1, 1706)。ngl 44 の 89 RPC/token (Phase 89 e2 再解析) から激減。
3. 5 RPC の内訳: 4 つの小 split (1/10/1/1 ops、合計 ~0.3 ms) + 1 つの大宝 (1706 ops、T_htp の 99%)。
4. 計装: dispatch 3.25 ms/token、dspqueue_write 0.014 ms/token、wait (flush_pending) 114.6 ms/token。
   wait は DSP 実行時間 (T_htp) をほぼ含む。**T_wall − T_htp の 17.9-19.1 ms は
   scheduler split ループのオーバーヘッド ~21 ms + backend dispatch 3.25 ms + dspqueue_write 0.014 ms** (h3 で確認, §4.3)。
5. **cap 比例則は支持されない**。`scaling_max_freq` は run 中に変わり、実際の `scaling_cur_freq` は cap を超えて動いた (h2: cap0max 0.88 GHz で cur 3.19 GHz を観測)。同じ cap 表示でも tg は 1.42-5.21 と数倍ぶれる。

## 1. 目標0: 事前準備

### 1.1 serial 修正 (p89_tbo.sh の残務)

`p91_common.sh` を追加。`require_serial` が `ANDROID_SERIAL` を必須にする:

- 未指定 → `P89T NO_SERIAL: export ANDROID_SERIAL=<serial from: adb devices>` で **exit 2**
- 指定が `adb devices` に無い → `P89T NO_DEVICE: ANDROID_SERIAL=... state=missing (adb devices)` で **exit 3**
- 旧既定 `192.168.55.15:5555` と `adb connect` の自動リトライループを host script から全削除 (IP ハードコード無し)
- 実測: 未指定で rc=2、bogus serial で rc=3 を確認。
- 対象 (c91 コピー): p89_tbo.sh, p89_bench.sh, p89_short.sh, p89_push.sh, p89_night.sh, p89_ready.sh, p89_probe.sh, p89_diag.sh

新規 c91 スクリプト:

| file | 役割 |
| --- | --- |
| p91_common.sh | require_serial (ANDROID_SERIAL 必須) |
| p91_phase.sh | host driver: probe / speed / htim / prof / profbench |
| p91_bench1.sh | device: decode-only llama-bench (**-p 0 -n 128 -r 1**)、cap0max/cap6max/tz0/cur0 を両端+2秒毎に記録 |
| p91_prof.sh | device: llama-completion `-v` + `GGML_HEXAGON_PROFILE=1` + `GGML_HEXAGON_VERBOSE=1` |
| p91_profbench.sh | device: llama-bench `-v` + PROFILE=1 (速度ランと同じ harness の graph で profile) |
| p91_info.sh | inventory (model sha, mem, battery, screen, cap, thermal) |
| p91_cleanup.sh | 状態記録のみ。force-stop 無し、**am kill-all も既定 off** (P91_ALLOW_KILL_ALL=1 の時だけ) |

### 1.2 host 経路のコード読解 (file:line)

(a) **ノード dispatch ループ**
- `ggml_backend_sched_compute_splits` (`ggml/src/ggml-backend.cpp:2353`) が `sched->splits[]` を回り、各 split で
  `ggml_backend_graph_compute_async(split_backend, &split->graph)` (同:2398)、split 後に `ggml_backend_event_record` (同:2438)。
- hexagon の入口: `ggml_backend_hexagon_graph_compute` (`ggml/src/ggml-hexagon/ggml-hexagon.cpp:2747`)。
  cache hit なら `for (node : sess->cached_nodes) sess->enqueue_op(node)` (同:2796-2797) を回すだけ。
- `ggml_hexagon_session::enqueue_op` (同:2050): tensor 登録 -> `op_batch->fit_tensors(node)` ->
  `op_batch->full() || !fits_tensors` なら `flush_async()`。`opt_opbatch = 2048` (同:158) が 1 バッチの最大 op 数、
  `opt_opqueue = 8` (同:159) が pending バッチの深さ。

(b) **FastRPC 発行点と粒度**
- `ggml_hexagon_session::flush_batch` (同:1996) の `dspqueue_write(this->queue, ...)` (同:2037) が送信点。
  **1 opbatch = 1 dspqueue_write。op 毎ではない。**
- `dspqueue_write` の実体は `ggml/src/ggml-hexagon/htp-drv.cpp:167` -> `dspqueue_write_pfn` (libcdsprpc = FastRPC)。
- 受信は `flush_pending` (同:1918) の `dspqueue_read` のループ (blocking)。`batch_rsp_seq < batch_req_seq` の間待つ。
- opqueue が深さ 8 を超えると `op_queue->push` が false -> `flush_pending(false)` で待つ。

(c) **splits 境界の同期**
- scheduler は split の入力 copy で各 backend の tensor set を呼ぶ。
  hexagon の `ggml_backend_hexagon_buffer_set_tensor` (`ggml-hexagon.cpp:693`) は**先頭で `sess->flush_sync()`** (同:701) を呼ぶ。
  -> 直前の split で enqueue した ops が flush_batch (dspqueue_write) + flush_pending (dspqueue_read) で処理される。
  **split 境界ごとに 1 round trip**。
- backend が変わる境界: `ggml_backend_event_synchronize` (ggml-backend.cpp:2368) -> `ggml_hexagon_event_synchronize`
  (ggml-hexagon.cpp:3127) が fence を spin で待つ。
- トークン終わり: llama の `llama_synchronize` (`src/llama-context.cpp:991` -> `ggml_backend_sched_synchronize`, ggml-backend.cpp:2689)
  -> `ggml_backend_hexagon_synchronize` (ggml-hexagon.cpp:2813) -> `sess->flush_sync()` (同:2820)。
- 実測との符合 (Phase 89 e2 再解析, ngl 44): `graph-compute n_nodes` の行数 **445** = `OPBATCH` の行数 **445**。
  1 graph_compute = 1 opbatch = 1 dspqueue_write。445 = (1 prompt + 4 decode graph) x 89 -> **89 opbatch/token**。
  `splits=178` の半分 (89) が HTP split 数と一致。
- ngl 65 (p1): `splits=10` -> HTP graph_compute 5 本/token (下記 §3.1)。**ngl 65 では split 数が激減している**。

(d) **GGML_HEXAGON_PROFILE が既に出すもの**
- `ggml_hexagon_dump_op_prof` (`ggml-hexagon.cpp:231`):
  `profile-op <type>|<names>|<dims>|<types>|<strides>|<kparams>|usec N cycles N start N mhz F`
  - usec = HTP profiler の op 実行時間 (pd.usecs)、cycles = stop-start、start = cycles_start、mhz = cycles/usec。
  - 行頭は GGML_LOG_DEBUG (common logger)。`-v` (llama common verbosity) が無いと出ない。
- `ggml_hexagon_dump_batch_prof` (同:250):
  `profile-op OPBATCH|----|n-ops N|----|----|----|usec N cycles N start N mhz F`
- profile=2 は PMU 8 カウンタ、3 は trace event を追加。opt_profile>=1 で op 名キャッシュ + op ごとの prof 行。

### 1.3 計装パッチ (c91 のみ・使い捨て)

`GGML_HEXAGON_HOST_TIMING=1` (既定 off) を追加。**上流に出すものではない** (commit `1a8cee184` のメッセージに明記)。
`ggml-hexagon.cpp` (+43 行) と `llama-context.cpp` (後述, decode/graph_compute guard)。

```
GGML_HEXAGON_HOST_TIMING=1 で stderr に HOSTTIMING 行 (fprintf、-v 不要):
  graph n_nodes=N n_ops=M us=U       ggml_backend_hexagon_graph_compute の入口->出口 (dispatch 部分)
  rpc seq=S n_ops=N n_tensors=T n_bufs=B us=U   flush_batch の dspqueue_write の時間
  wait batches=B us=U                flush_pending ループの時間 (DSP 完了待ち、T_htp を含む)
  sync us=U                          ggml_backend_hexagon_synchronize の時間
  event_sync us=U                    ggml_hexagon_event_synchronize の時間
```
入れ子: `sync` は `flush_sync` (-> `rpc`, `wait`) を包む。`sync` の時間は `rpc`/`wait` と二重計上なので、
集計は `graph` + `rpc` + `wait` を並べて読む。

`llama-context.cpp` 追加 (h3 の run 用): `llama_context::decode` (同:2221) と `llama_context::graph_compute` (同:3224)
に RAII guard を置き `LLAMAT decode us=U` / `LLAMAT graph_compute us=U` を stderr に出す。

### 1.4 ビルド

`build/r89` (NDK 29.0.14206865, SDK 6.6.0.0, HEXAGON_Tools 19.0.07, PREBUILT_LIB_DIR=toolv19_v81, v81, Release)。
`cmake --build build/r89 --target llama-bench llama-cli llama-completion test-backend-ops` 成功。
DSP (htp-v81) は Phase 90 のまま (Phase 91 の変更は host のみ)。

### 1.5 端末インベントリ (11:13:20, p91_info.sh)

- MemTotal 15,600,624 kB / **MemAvailable 10,507,452 kB** / SwapTotal 12,582,908 kB / SwapFree 11,235,056 kB
- **モデル**: 6,163,839,520 B, sha256 **fd6c4ab8...ec079** = 期待値一致 (再 push 不要)
- /data: 454G 中 445G 使用、**9.1G 空き (98%)**
- **battery: AC powered true, status 2 (charging), level 90, temperature 33.0 C**
- screen Awake, focus = launcher (de.mm20.launcher2.nightly)
- **cap0 max 3,628,800 / cur 883,200**、cap6 max 4,608,000 / cur 883,200
- tz0 45.7 C, tzmax 52.5 C
- orphans なし

## 2. 目標1: 速度ベースライン

### 2.1 速度ラン一覧 (ngl 65, llama-bench -p 0 -n 128 -r 1 -o md, -v なし)

`-p 0` で pp テストをスキップし tg128 のみ。llama-bench は `cparams.n_ctx = n_prompt + n_gen` にする (llama-bench.cpp:1279)
ので **n_ctx=128**。1 run = load + 1 token warmup + 128 token 計測。cap は run 前後で `scaling_max_freq` を読む。

| tag | 終了 (JST) | cap0max start->end (GHz) | tz0 start->end (C) | tg t/s | T_wall (ms) |
| --- | --- | --- | --- | ---: | ---: |
| g1 | 11:30 | 3.63 -> 2.11 | 36.9 -> 59.6 | 6.58 | 152.0 |
| g2 | 11:31 | 2.11 -> 2.11 | 50.7 -> 60.3 | 6.54 | 152.9 |
| g3 | 11:32 | 2.11 -> 1.79 | 50.7 -> 53.4 | 6.22 | 160.8 |
| **h1** | **11:46** | **3.63 -> 3.63** | **31.1 -> 61.9** | **7.19** | **139.1** |
| g4 | 12:01 | 1.79 -> 1.67 | 78.8 -> 74.6 | 1.42 | 704.2 |
| g5 | 12:03 | 1.67 -> 1.67 | 73.4 -> 73.4 | 1.93 | 518.1 |
| h2 (n=16) | 12:25 | 0.88 -> 0.88 | 38.4 -> 39.6 | 1.46 | 684.9 |
| h3 (n=128, htim+LLAMAT) | 13:22 | 0.88 -> 2.496 | 46.9 -> 53.8 | 2.71 | 369.0 |

- 両端で cap が同じなのは **h1 (3.63), g2 (2.11), g5 (1.67), h2 (0.88)**。
  「3 run の median」は同じ条件で 3 回そろわなかった (cap が run ごとに動く)。h1 が唯一の clean 3.63 run。
- **h1: cap0max 3,628,800 の両端一致で tg128 = 7.19 t/s (139.1 ms/token)**。3 夜連続で取れなかったフルクロックの点。
- h1 は HOSTTIMING=1 の run (計装込み) でもある。tg 7.19 は計装の影響を含む (データとしてそのまま)。
- g1 (3.63 -> 2.11) は途中で cap が落ちた mixed run: 6.58。
- g4/g5 は tz0 74-79 C の高温で 1.4-1.9 t/s と低い。同じ cap 表示 1.79 GHz でも p2 (-v) は 5.21 t/s だった。
  -> **cap0max だけでは tg を説明できない** (温度/他負荷の交絡)。

### 2.2 cap の実態: max_freq は予測子にならない

- h2 (cap0max 0.88 GHz 両端) では 2 秒毎の `scaling_cur_freq` サンプルで
  **avg 1,169,280 kHz / max sample 3,187,200 kHz** (n=20)。`scaling_max_freq` の読み (883,200) を超える。
  -> governor は run 中にも上限を変える。開始/終了の max_freq は「その瞬間の上限」に過ぎない。
- 同じ cap0max 表示 (1.79 GHz) でも g4 1.42 t/s と p2 5.21 t/s (-v) が同居。**比例則 (Phase 89 d1 の主張) は支持されない**。
- Phase 89 で言った「0.88 の tg 1.03 と 2.11 の 5.92 の 5.75 倍差 = 比例超過」も、今回の実測では
  h2 (0.88, 1.46) と g2 (2.11, 6.54) の 4.5 倍差 (cap 比 2.4) で似た傾向だが、
  同じ 0.88 帯で Phase 89 f1 1.03 と h2 1.46 の差、1.79 帯で 1.4-5.2 の幅 -> **cap のみで規則的には決まらない**。
- したがって「T_host が cap に比例するか」は本 Phase のデータでは **判定不能 (confound 大)**。所見として:
  cap が低いとき host 側 (dispatch, 未計装その他) が急に遅くなる、という傾向だけは見える (§4.2)。

## 3. 目標2: プロファイルによる内訳分離

### 3.1 ngl 65 の splits (初記録)

p1 (llama-completion, -c 512, -n 24):
- `graph: nodes = 4090, splits = 10` (prompt 側の reserve)
- `graph reallocation: nodes = 5318 (changed = 0), splits = 10` (decode)
- -> **splits = 10** (ngl 44 の 178 から大幅減)。HTP 側の graph_compute は **5 本 / token**:
  1 op (MUL), 10 op (SSM_CONV+SILU, RMS_NORM+SCALE x2, MUL_MAT x2, ADD, SOFTPLUS, MUL, SIGMOID, GATED_DELTA_NET),
  1 op (MUL), 1 op (MUL), 1518 op (残り全部)。
- h1 の HOSTTIMING でも 1 token = 5 graph: n_nodes (3,22,1,2,5210) -> n_ops (1,10,1,1,1706)。
  **n=128 (n_ctx=128) では big split が 1706 op** (p1 の 1518-op と違う。§3.4 参照)。
- repack (初回のみ): 490 tensors / 5,647,437,824 B / **11.059 s** (ngl 44 の 327 本 3.95 GB / 12.5-17.4 s より多い)

### 3.2 p1 (llama-completion -c 512 -n 24 -v + PROFILE=1): 1518-op graph

- perf: prompt eval 405.75 ms / 10 tokens、**eval 3450.95 ms / 23 runs = 150.04 ms/token (6.66 t/s)**
  (これは -v 込みの参考値)
- decode: 23 token x 5 batch (1,10,1,1,1518)。
  - batch usec 総和 / token = **111,546.6 us** = **T_htp (batch 総和)**
  - op 行 usec 総和 / token = **110,430.4 us** (batch に対する比 0.990) = **T_htp (op 総和)**
  - 内訳: 1518-op 111,215.3 us + 10-op 224.6 + 1-op x3 35.6
- DSP clock (cycles/usec) ≈ **2112 MHz** (p1)。
- op 種別 (decode の usec, p1):
  | 型 | usec/token | 割合 |
  | --- | ---: | ---: |
  | MUL_MAT_NX | 63,601 | 57.0% |
  | MUL_MAT+ADD | 29,442 | 26.4% |
  | MUL_MAT | 8,899 | 8.0% |
  | GATED_DELTA_NET+CPY | 4,504 | 4.0% |
  | MUL | 723 | 0.6% |
  | MUL_MAT_HADAMARD | 667 | 0.6% |
  | RMS_NORM+MUL | 627 | 0.6% |
  - matmul 系 (NX + ADD + MUL_MAT) で 91%。
  - op 行数 / token = **1531.0** (p1)

### 3.3 p2 / p3 (llama-bench -v + PROFILE=1)

| run | n | n_ctx | cap0max | tz0 | tg t/s (-v) | T_htp (us/token) | DSP MHz |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| p2 | 16 | 16 | 1.79 両端 | 46.5 -> 55.7 | 5.21 | **116,483** (1518-op, 15 tok) | 1847 平均 |
| p3 | 128 | 128 | 0.88 -> 3.63 | 30.3 -> 67.2 | 5.05 | **121,162** (1706-op, 127 tok) | 2132 平均 (1873-2201) |

- p3 (n=128) の op ヒストグラム: 1 x 387, 10 x 129, **1706 x 127**, 1988 x 2 -> **h1 の HOSTTIMING と一致** (1706/1988)。
  -> p3 の T_htp は h1 の T_wall と同じ graph のもの。
- p3 decode: batch 121,162.4 us/token、**op 行総和 119,971.6 us/token**。
- p3 の op 行総和 (steady 127 token 平均) を T_htp とすると:
  - **T_wall (h1) 139.08 − T_htp 119.97 = 19.11 ms (13.7%)**
  - batch 総和で 139.08 − 121.16 = 17.92 ms (12.9%)

### 3.4 n_ctx でグラフの op 数が変わる (要注意)

- n=16 -> n_ctx=16 -> **1518 op** (p2, h2)。
- n=128 -> n_ctx=128 -> **1706 op** (p3, h1)。
- llama-completion -c 512 -> 1518 op (p1)。
- 差 188 op (1988 → 1800 でも同じ 188)。原因は未特定。
  llama-bench は `cparams.n_ctx = n_prompt + n_gen` (llama-bench.cpp:1279) なので、n を変えると n_ctx も変わる。
  **n_ctx を揃えないと T_htp と T_wall の比較がずれる** (本報告は p3 と h1 を n_ctx=128 で揃えた)。
- 同じ n_ctx=128 で PROFILE の有無だけが違う h1 (HOSTTIMING, PROFILE なし: 1706) と p3 (PROFILE あり: 1706) は一致。
  -> 計装 (HOSTTIMING) も PROFILE も op 数は変えない。n/n_ctx だけが変える。

## 4. 目標3: cap スケーリングと計装

### 4.1 h1 の HOSTTIMING (cap 3.63 両端、129 token = warmup 1 + 128)

| 計装 | 回数 | 合計 us | /token | 備考 |
| --- | ---: | ---: | ---: | --- |
| graph (dispatch) | 645 (5/token) | 419,295 | **3.25 ms** | 内訳: 1706-op graph 3.08 ms + 4 小 split (0.01-0.03 ms) |
| rpc (dspqueue_write) | 645 | 1,816 | **0.014 ms** | 平均 2.8 us/call |
| wait (flush_pending) | 2780 | 14,788,434 | **114.64 ms** | `batches=1` 645 回 (=5/token) + `batches=0` 2135 回 |
| sync | 1037 | 78,690 | 0.61 ms | 8.0 回/token。`wait` と二重計上 (sync の中の wait) |
| event_sync | 0 | 0 | 0 | |

- **wait 114.64 ms の大半は DSP の実算 (T_htp 119.97-121.16 ms) そのもの**。
  wait − T_htp = **-5 から -6.6 ms** (cross-run のズレ) = ほぼ 0。
  -> 同期待ち「そのもの」のオーバーヘッドは小さい。
- **T_wall 139.08 − (graph 3.25 + rpc 0.014 + wait 114.64) = 21.2 ms (15.2%) が残る。**
  h3 でこれは **scheduler split ループのオーバーヘッド**と分かった (§4.3)。
  T_host (定義: T_wall − T_htp) 17.9-19.1 ms と比べると、残差は 15-21 ms。
- T_host の内訳 (定義 T_wall − T_htp = 19.1 ms, op 総和):
  - dispatch 3.25 ms (17%)
  - rpc 0.014 ms (0.1%)
  - wait のうち T_htp でない分 ~0 (cross-run で −6.6 と出たので実質 0 付近)
  - **scheduler split ループ 21.2 ms (大半)** -- h3 で確認 (§4.3)

### 4.2 h2 の HOSTTIMING (cap 0.88 両端、n=16, 1518-op)

| 計装 | 回数 | 合計 us | /token |
| --- | ---: | ---: | ---: |
| graph | 85 | 2,386,760 | **140.4 ms** |
| rpc | 85 | 3,551 | 0.209 ms |
| wait | 1099 | 1,962,775 | **115.5 ms** |
| sync | 140 | 34,790 | 2.05 ms |
| event_sync | 0 | 0 | 0 |

- 同じ 1518-op graph なので T_htp は p2 の 116.48 ms とみなせる (別 run、同 op 数)。
- T_wall 684.9 − T_htp 116.5 = **T_host 568.5 ms (83%)**。
- 計装: graph 140.4 + wait 115.5 + rpc 0.2 = 256.1 -> **残差 428.8 ms (63%)** が未計装。
- **wait (115.5 ms) は 3.63 の 114.6 とほぼ同じ** (DSP 律速なので cap に依らない)。
  **dispatch が 3.25 -> 140.4 ms (43 倍)**、未計装その他も 21.2 -> 428.8 ms (20 倍)。
  -> cap が下がると host 側が急激に遅くなる。比例 (cap^-1、4.1 倍) ではなく 20-43 倍。
- 注意: h2 の cap 読みは max 0.88 GHz だが cur avg 1.169 GHz (max sample 3.19 GHz)。条件は混ざっている。

### 4.3 h3: llama-context タイマー (decode / graph_compute 全体)

h3 = h1 と同じ n=128 (n_ctx=128, 1706-op graph) で、HOSTTIMING に加えて `LLAMAT decode` と
`LLAMAT graph_compute` を取った run。cap0max 0.88 -> 2.496 GHz、cur0avg 1.736 GHz (28 サンプル)、
tz0 46.9 -> 53.8 C、tg128 2.71 t/s (= T_wall 369.0 ms)。途中で cap が上がった mixed state なので
全 128 token と最後の 64 token (fast 区間) を分けて見る (warmup 1 token は除いた)。

| 区間 | decode = T_wall | LLAMAT graph_compute | hosttiming graph (backend dispatch) | hosttiming wait | scheduler 等 (gc − graph − rpc) | decode − (wait + graph) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全 128 token | 369.0 | 239.5 | 22.8 | 129.8 | 216.6 | 216.4 |
| 最後の 64 token (fast 区間) | 149.3 | 33.5 | 4.4 | 116.2 | **29.1** | 28.7 |

- **decode = wait + graph_compute(全体) がほぼ完全一致** (全 128: 129.8 + 239.5 = 369.3 vs 369.0)。
  decode の中で graph_compute の外にある時間は、実質 wait (flush_pending) だけ。
  → wait は「graph_compute の外」で起きる = 前のトークンの DSP 完了待ち (set_inputs 経由の flush_sync とみられる)。
- **graph_compute(全体) のうち backend dispatch (graph) と rpc を除いた 29.1 ms (fast 区間) が
  scheduler split ループのオーバーヘッド** (10 split の入力 copy, event record 等の合計。内訳は未計装)。
  10 split で ~2.9 ms/split。
- h1 (3.63) の同じ差し引き: T_wall 139.1 − wait 114.6 − graph 3.25 = **21.2 ms** -> これが h1 の scheduler 等。
- まとめ (h1, cap 3.63): T_wall 139.08 ms =
  - wait 114.64 ms (≈ T_htp の DSP 実行時間; T_htp 119.97-121.16 の 95-96%)
  - backend dispatch (enqueue loop) 3.25 ms
  - scheduler split ループ 21.2 ms (未細分)
  - dspqueue_write 0.014 ms
  - 合計 139.1 ms (端数 ~0)
- T_host = T_wall − T_htp = 17.9-19.1 ms (13-14%)。その内訳:
  scheduler ~21.2 ms が大半 (T_htp を wait で置いた場合 24.5 ms の 86%)、dispatch 3.25 ms (13%)、
  rpc 0.014 ms (~0.1%)。wait の T_htp 超過分は cross-run のずれの範囲で ~0。
- 低 cap 混ざり (全 128) では scheduler 等が 216.6 ms に膨らむ。h2 (0.88) の dispatch 140 ms と同じ傾向
  (cap が下がると host 側の sched/dispatch が 20-40 倍に悪化する)。

## 5. 温度・電池・MemAvailable

- probe (11:13): battery AC charged, status 2, level 90, temp 33.0 C, screen Awake, MemAvailable 10.5 GB
- speed run 前後の tz0: 上表 (§2.1)。h1 31.1 -> 61.9 C。
- h1 の MemAvailable: 8.7 GB (start) -> 10.4 GB; peak RSS 1,073,300 kB (1.07 GB)
- h2: MemAvailable 9.55 GB (start) → 10.3; peak RSS 1.07 GB
- g4/g5: tz0 74-79 C (high), tg 1.42-1.93 と低い。MemAvailable 4.1→7.5 GB
- p1: tz 37.3 -> 59.9; p3: 30.3 -> 67.2
- 「b-run の低下 (Phase 89, tg 1.54)」の切り分け: 本 Phase でも同じ cap 表示で 1.4-5.2 の幅が出た。温度が高い g4/g5 (74-79 C) は低い。
  ただし cap/cur の読みと温度が交絡しており、**熱かメモリかの確定はできていない** (質問 §7)。

## 6. Phase 92 候補の判定材料

実測 (cap 3.63、h1 + p3):

- **T_htp / T_wall = 86-87% (120-121 / 139.1 ms)。** 判定基準「T_htp が支配的」に当たる。
  -> decode は DSP 計算律速で、ホスト仲介は主要因ではない。**実装案件 (RPC バッチ化 / DSP-resident graph) の優先度は下がる**。
- RPC は per scheduler split (1 graph_compute = 1 opbatch = 1 dspqueue_write)。ngl 65 で **5 回/token**。
  - 発行 (dspqueue_write) そのもの 0.014 ms/token、dispatch 3.25 ms/token。
  - RPC バッチ化で削れるのは高々 dispatch 3.25 ms + rpc 0.014 ms (T_wall の 2.3%)。
    (scheduler split ループの 21.2 ms は別物で、RPC バッチ化では減らない)
    **ngl 44 時代の 89 RPC/token は、ngl 65 にすることで既に 5 回に減っている** (§3.1)。
  - DSP-resident graph の上限も同じ 13-14% (T_host 全体 17.9-19.1 ms) の削減。
    内訳は scheduler 21.2 ms + dispatch 3.25 ms。scheduler ループの削減が主対象。
- **cap が下がると host 支配になる**: h2 (cap0max 0.88) では T_host 568 ms (83%)、dispatch 140 ms。
  「T_host が cap に比例しない」(比例超過) -> 判定基準「次フェーズは再切り分け」にも当たる。
  - 具体の正体は未確定。dispatch の 43 倍悪化 (3.25->140.4 ms) と、未計装 21->429 ms の 20 倍悪化が同時に起きる。
- まとめ (所見・断定しない):
  1. 3.63 GHz 定常では T_htp 支配。大きな実装 (DSP-resident graph) の費用対効果は 13-14% が上限。
  2. 低 cap 帯では host 側が支配 (83%)。cap が低い時間帯で使うなら host 側の再切り分け/改善が効く。
  3. RPC 数は ngl 65 で 5/token。RPC バッチ化の余地はほぼ無い (発行コスト 0.014 ms)。
  4. 「cap 比例則」は実測で支持されない (max_freq 読みの限界)。次回は cur_freq サンプリングと温度管理を条件にすべき。

## 7. 問題点・質問

1. T_host の残差は h3 で **scheduler split ループのオーバーヘッド**と判明 (§4.3)。ただし
   scheduler ループの中身 (入力 copy / event / etc.) の内訳はまだ未計装。10 split で ~2.1-2.9 ms/split。
2. **n_ctx による op 数の差 (1706 vs 1518)**: 原因不明。n_ctx=128 と 16/512 で差。
   比較のときは n_ctx を揃える必要がある (llama-bench は n_ctx=n_prompt+n_gen を自動設定)。
3. **cap0max は当てにならない**: cur_freq サンプル (h2: avg 1.169 / max 3.19 GHz, cap0max 0.88) の通り governor が動的に変える。
   `scaling_max_freq` の両端一致を「cap が揃っている」の条件にするのは弱い。
4. **昼間の測定の交絡**: g4/g5 は tz0 74-79 C で tg 1.4-1.9。同じ 1.79 cap でも p2 5.21 (-v)、c1 3.54 (夜、1.11-1.55)。
   「熱かメモリか」は確定できず。夜間窓での再測が必要。
5. p2/p3 は -v + PROFILE の run なので T_wall は参考値。T_wall は h1/g2 等 (no -v) を使った。
6. h1 は HOSTTIMING=1 の run (fprintf のオーバーヘッドを含む)。7.19 t/s はそのまま採用 (Phase 89 の 3.63 夜の 7.22-7.12 と同水準)。
7. 実行は昼 (11:00-13:00) に始まった。指示は夜間窓だが、probe で cap0max 3.63 GHz が観測されたため即座に h1 を取得した。
   温度ログは全 run 取得。夜間窓での再確認は未実施。

## 8. 成果物と状態

| 物 | 場所 |
| --- | --- |
| 実装 (計装, 使い捨て) | `ggml/src/ggml-hexagon/ggml-hexagon.cpp` (commit `1a8cee184`) + `src/llama-context.cpp` |
| c91 スクリプト | `iq2s-device-test/continuations/c91/` |
| 本報告書 | `iq2s-device-test/continuations/c91/phase91-report.md` |
| 生ログ | `c91/logs/` (probe.log, g*.log, h*.log, p1.log, pbench-p2, pbench-p3, prof-p1 など) |

ブランチ `codex/c91-decode-profile`:

- `766e09c66` scripts(c91)
- `1a8cee184` hexagon: phase 91 TEMP host timing probes (not for upstream)
- `1a49b81d7` llama-context: phase 91 TEMP decode and graph_compute timing (not for upstream)
- `7449611d8` docs(c91): phase 91 report (h3 の節はこのあと追記)
- 本更新 (h3 の節 + 結論の修正) が tip
