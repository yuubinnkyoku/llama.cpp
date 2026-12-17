# Phase 89: TQ1_0 tiled 実機検証 (実機セッション・npu-gate 運用)

作業日: 2026-12-17 16:14- (JST)。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c88` (branch `codex/c88-tq10-tiled`)。
指示書: Phase 89指示書 (Vibe, 2026-12-17)。対象端末: NX741J (Snapdragon 8 Elite, HTP v81)。

## 0. 判定サマリ

| 目標 | 判定 | 内容 |
| --- | --- | --- |
| 0 事前準備 | **PASS (ホスト側) / BLOCKED (端末側)** | build の同一性確認・GGUF 形状監査・計測手順の確定・script 整備まで完了。端末が応答しないため push 以降は未実施 |
| 1 tbo 数値ゲート | **BLOCKED** | 端末不在 (§1) |
| 2 速度測定 | **BLOCKED** | 端末不在 (§1) |
| 3 RAM・熱 | **BLOCKED** | 端末不在 (§1) |
| 4 報告書 | 本報告書 | host 側の検証結果と、端末復帰時にそのまま叩ける手順 (§3) |

一行: **端末がセッション中に一度も応答せず、数値ゲートも速度も測れていない。** ホスト側で可能な検証はすべて終え、実機用の script と手順は確定済み。端末が戻れば §3 の 4 コマンドで完結する。

## 1. 端末の状態 (エビデンス)

2026-12-17 16:16, 16:26, 16:29, 16:39, 16:49 に確認。いずれも「端末なし」。

| 経路 | 結果 |
| --- | --- |
| USB (adb) | `adb devices` = 0 devices。PnP の `ZTE Handset ADB Interface` は Status=Unknown (未接続の残骸)。Android の USB デバイスは列挙されていない |
| TCP 192.168.55.15:5555 | `cannot connect ... 10060`。host は Wi-Fi 192.168.55.16/24 にいるが、ARP テーブルに .15 が無い (LAN に居ない) |
| LAN の他ホスト (.12/.13/.18/.101/.102) | ポート 5555 は全て閉 |
| Tailscale | `nx741j` = 100.108.106.81, **offline, last seen 2h ago** (16:35 時点で約 14:20 が最終確認) |
| npu-gate | 16:16 に `gate with --project tq1_0` を取得して probe を実行、端末不在で exit 3 (P89PROBE NO_DEVICE)。ロックは正常に解放済み |

先行試行の痕跡: `D:/npu-gate/audit.log` に 2026-12-17 02:21, 02:33, 02:42 の `project=tq1_0` セッション (各 28-76 秒) がある。ログが残っていないため、同じく端末不在で即終了したものと推定する (同日 02:42 以降、端末は一度もゲート経由で触られていない)。

補足: 端末は Tailscale で「2h ago」まで見えていた。つまり電源は入っていたが、現在は Wi-Fi/Tailscale とも落ちている (doze か機内モードか電源断)。USB でも見えないため、物理的に host から外れている。

ゲートの状態記録 (測定報告に添付する `gate status`。端末不在のため mem は到達不能):

```
== NPU gate status 2026-12-17 16:29:11 ==
lock:   free
token:  (none)
mem:    端末到達不能（adbを確認）
```

## 2. 事前準備 (ホスト側で完了した検証)

### 2.1 build の同一性

`build/r89` は 2026-12-17 00:48-00:59 に生成済み。worktree は clean で HEAD = `4a7880ff6`。

- 構成: NDK 29.0.14206865 / SDK 6.6.0.0 / HEXAGON_Tools 19.0.07 / `PREBUILT_LIB_DIR=toolv19_v81` / `ANDROID_ABI=arm64-v8a` / `DSP_VERSION=v81` / `GGML_HEXAGON_STUB=OFF` / `LLAMA_BUILD_TESTS=ON`
- **DSP ライブラリに TQ1_0 tiled kernel が入っていることをシンボルで確認**: `libggml-htp-v81.so` に `tiled_vec_dot_tq1_0_32x1`, `tiled_vec_dot_tq1_0_32x2` が存在する (§2.1 の確認は「ビルドが stale で tiled が入っていない」事故を潰すため)
- `cmake --build build/r89` の増分は up to date

push 用バイナリ (`build/r89/push`, strip 済み。DSP のみ無 strip) の sha256 先頭 16 桁:

| file | sha256 (first 16) |
| --- | --- |
| llama-cli | 2FF7BE96FCF0349C (再ビルド前の値。§2.5 の変更後に再生成) |
| llama-bench | 480C345D27C1352A (同上) |
| test-backend-ops | EEAB2D4ADE5B0C54 (同上) |
| libggml-hexagon.so | 6D4CE09B590E1954 (同上) |
| libggml-htp-v81.so | A80BFECDE890D72F (同上) |

§2.5 の host 側変更 (計測用の 1 行ログ) の後で `push/` を作り直してある。実機に上げる直前に `p89_push.sh` が device 側で `sha256sum` を出すので、その値と `push/` の値を突き合わせること。

**push 所要時間の見積り (実測ではなく仮定)**: モデル 6,163,839,520 B。USB 経由で 30-40 MB/s なら 160-210 s、Wi-Fi adb で 10 MB/s 前後なら 10 分強。バイナリは合計約 20 MB なので無視できる。実測値は `p89_push.sh` の `P89P push_seconds` に出る。端末側の sha256sum は 6 GiB で 30-60 s 程度。

### 2.2 GGUF の形状監査 (端末なしでできる検証)

`D:/models/loyal-6gb/loyal-6gb.gguf` を直接 parse した (`p89_gguf_shapes.py`)。

| 項目 | 値 |
| --- | --- |
| n_tensors | 851 (tq1_0 400 / f32 353 / f16 96 / q3_k 1 / q2_k 1) |
| arch | `qwen35` (Qwen3.5-27B ternary), n_embd 5120, n_ffn 17408, ctx 262144 |
| **block_count** | **65** (指示書の「64層」ではない。ngl 44 は 44/65) |
| TQ1_0 の ne0 | **すべて 256 の倍数 (違反 0 件)** |
| TQ1_0 の形状 | (5120,6144)x48, (5120,10240)x48, (17408,5120)x64, (5120,17408)x128, (6144,5120)x64, (5120,1024)x32, (5120,12288)x16 |
| テンソル実バイト | 5.7302 GiB |
| TQ1_0 raw -> tiled | 4.7791 GiB -> **5.8411 GiB (+22.22%)** |
| モデル tiled | **6.7922 GiB (+1.0620 GiB)** |

- `ne0` が全て 256 の倍数であることを確認した。repack の `GGML_ASSERT(t->ne[0] % 256 == 0)` (htp-repack.cpp) は実機で踏まない。この 1 点は端末なしで潰せるリスクだった。
- 指示書の 6.803 GiB と本計算の 6.7922 GiB の差 0.011 GiB は、GGUF のメタデータ/アラインメント分 (ファイル 5.741 GiB vs テンソル 5.7302 GiB)。Phase 88 の 6.803 GiB はファイルサイズ起点、本計算はテンソル起点で、両方正しい。プロセスの実メモリとしては 6.8 GiB 前後を見込む。

### 2.3 tbo ケースの実在確認 (host stub ビルド)

`build-stub-ninja/bin/test-backend-ops.exe support -o MUL_MAT -b HTP0 -p 'type_a=tq1_0,'` を実行。

- 48 件。**41 SUPPORTED / 7 NOT SUPPORTED** で Phase 88 の記録と一致
- NOT SUPPORTED 7 件は全て `m=64,n=*,k=256,bs=[3,2]`。全 tiled 型共通の batched 拒否 (バグではない) を再確認
- perf 用に **tq1_0 と q4_0 の両方が存在する同形状** を確定した: (m=4100, n=2, k=256), (m=1000, n=16, k=1024), (m=3000, n=16, k=512), (m=48, n=16, k=2560)。test-backend-ops の perf は「既存のテストケース」しか走らせられない (params filter は regex で選択のみ) ため、この確定が要る。filter 文字列は `type_a=tq1_0,type_b=f32,m=4100,n=2,k=256,` の形で一致する (vars の並びは type_a,type_b,m,n,k,bs,nr,per,...)
- 2560 と 256 の prefix 衝突は末尾カンマで回避している

### 2.4 ホスト tile model の再実行

`build-stub-ninja/bin/tq1_0_tile_model.exe` (Phase 88 のもの) を再実行。**ALL PASS** (2 形状、要素/d/unpack 往復/内積リプレイ)。Phase 88 から tree が変わっていないことの確認。

### 2.5 repack 計測のための host 側 1 行ログ (コード変更)

指示書の「ロード時間と repack 時間を別々に記録」を満たすため、`ggml_hexagon_graph_repack()` に合計時間のログを 1 行追加した (ggml-hexagon.cpp、host 側のみ、DSP は無変更)。

```
ggml-hex: HTP0 rt-repack total n-tensors 400 bytes 5131468800 time 12.345 s
```

`ggml_hexagon_tensor_repack()` の戻り値を `void` -> `size_t` (repack したバイト数、skip 時 0) に変えただけで、挙動は変えていない。この変更が無いと repack 時間を分離できない理由は §2.6。

### 2.6 計測手順の確定 (コードを読んで判明したこと)

指示書の想定と違っていた点を含む。実機で迷わないように記録する。

1. **repack は model load ではない。** `ggml_hexagon_graph_repack()` は `graph_compute` (初回) と `graph_optimize` (スケジューラの reserve) から呼ばれる。llama の context 生成時に graph reserve が走るので、実測上は **context 生成時間の中**に入る。
2. したがって llama の perf 行の `load time` (llama_perf_context_print, t_load_ms = context 生成) は repack を含む。model のファイル読み込み時間はここに入らない。
3. **`GGML_HEXAGON_RT_REPACK=0` は対照実験に使えない。** 非 tiled の TQ1_0 HVX kernel が存在しない (matmul-hvx.c の TQ1_0 は tiled の 2 本だけ)。RT_REPACK=0 にすると TQ1_0 の MUL_MAT は HTP で実行できない。当初 script に入れていたこの比較は削除した。
4. **llama-bench は model を test 間で保持し、各 test の前に warmup を 1 回走らせる** (llama-bench.cpp 2331 "keep the same model between tests", 2403 "warmup run")。よって測定 rep は repack を含まない。pp512/tg128 の数字は kernel 定常速度として読める。
5. splits は llama の `graph: nodes = N, splits = M, ...` (llama-context.cpp:976, INFO) を stderr から拾う。`op batching` の n-ops ではない。
6. profile 行は `ggml-hex: HTP0 profile-op MUL_MAT|...|tq1_0,...|usec N ...` の形で型名を含む (HTP_OPFMT_PROF は TYPES を含む)。

## 3. 実行手順 (端末が戻ったら叩くもの)

前提: `bash` (Git Bash), `adb` は `D:/android-sdk/platform-tools`, 端末は USB か `192.168.55.15:5555`。全 step が npu-gate 経由で、gate の終了コードを確認する。

```bash
cd /d/ghq/github.com/yuubinnkyoku/llama.cpp-c88
S=iq2s-device-test/continuations/c89

# 1) 接続確認 + 端末インベントリ (RAM/空き/温度/モデル有無)
bash /d/npu-gate/gate.sh with --project tq1_0 -- bash $S/p89_probe.sh
echo "rc=$?"

# 2) バイナリと Loyal 6GB の push (モデル sha256 を device 側で照合)
bash /d/npu-gate/gate.sh with --project tq1_0 -- bash $S/p89_push.sh build/r89
echo "rc=$?"

# 3) 数値ゲート (48 件、41 pass + 7 は既知の bs=[3,2] 拒否)
bash /d/npu-gate/gate.sh with --project tq1_0 -- bash $S/p89_tbo.sh test
echo "rc=$?"

# 4) tbo perf (tq1_0 と q4_0 の同形状比較)
bash /d/npu-gate/gate.sh with --project tq1_0 -- bash $S/p89_tbo.sh perf
echo "rc=$?"

# 5) Loyal 6GB: load/repack 分離 -> pp/tg 3 run -> profile evidence
bash /d/npu-gate/gate.sh with --project tq1_0 --min-mem 8 -- bash $S/p89_bench.sh
echo "rc=$?"

# 最後に必ず
bash /d/npu-gate/gate.sh status
```

判定の目安:

- gate の exit 74 は結果破棄 (run 無効)。75/76 は BLOCKED。
- step 3 で失敗したら、指示書の切り分け順 (i) 2-bit コードの読み取り順 -> (ii) 活性 Q8_0 タイルの並び -> (iii) d の適用位置 -> (iv) vrmpyacc のバイト順 で、`logs/tbo/tq1_0.txt` の FAIL ブロック (期待値と実測の先頭要素) をそのまま報告書に貼る。**実機で「たぶん合う」を繰り返さない。**
- step 5 で OOM/kill が出たら、その時点の ngl と MemAvailable を記録して `NGL=` を下げて 1 回だけ再試行する (例: `NGL=40 bash $S/p89_bench.sh`)。
- `logs/` 配下に run ごとの生ログ (`*.log`, `run-*/`, `load-*/`) が残る。報告書にはそこから転記する。

## 4. 測定結果

**未実施 (端末不在)。** 数値は空欄ではなく「測っていない」と明記する。

### 4.1 tbo 数値ゲート

| 項目 | 値 |
| --- | --- |
| 48 件の pass/fail | NOT MEASURED |
| 失敗時の生ログ | NOT MEASURED |
| MUL_MAT_ID | 実施しない (指示書どおり。Loyal は dense) |

### 4.2 tbo perf (us/run)

| 形状 | tq1_0 | q4_0 | 比 |
| --- | --- | --- | --- |
| m=4100,n=2,k=256 | NOT MEASURED | NOT MEASURED | - |
| m=1000,n=16,k=1024 | NOT MEASURED | NOT MEASURED | - |
| m=3000,n=16,k=512 | NOT MEASURED | NOT MEASURED | - |
| m=48,n=16,k=2560 | NOT MEASURED | NOT MEASURED | - |

Phase 88 の概算 (Q4_0 比 1.3 倍前後遅い) は実測で置き換える予定だったが、未検証のまま。

### 4.3 Loyal 6GB (ngl 44, pp512 / tg128, 3 run median)

| 項目 | 値 |
| --- | --- |
| load time (perf 行) | NOT MEASURED |
| repack time (rt-repack total) | NOT MEASURED |
| pp512 (t/s) | NOT MEASURED |
| tg128 (t/s) | NOT MEASURED |
| splits (graph 行) | NOT MEASURED |
| peak RSS / MemAvailable | NOT MEASURED |
| 熱 (tzmax) | NOT MEASURED |

比較基準 (Phase 87 の CPU): pp512 3.60 t/s, tg128 1.57 t/s (4 スレッド)。対比表は測定後に埋める。

## 5. RAM・熱

未実施。測定時は `p89_bench1.sh` が run ごとに peak RSS (VmHWM) と thermal zone の最大値を、`p89_load.sh` / `p89_evid.sh` も同様に記録する。splits が揺れた場合は温度と並記する (rtfx 揺れの知見)。

## 6. Phase 90 候補 (測定後に確定)

速度が足りない場合: (1) HMX w8a8 経路 (`rescale_tq1_0_weight_superblock`)、 (2) HMX への f16 dequant 経路。速度が足りる場合: 上流 PR 化の検討。
数値が合わない場合: 切り分け順 (§3) の (i)-(iv) を 1 つずつ。特に (ii) 活性タイルの並びは、Q2_0 と TQ1_0 の repack が同じ `plane=k/16, byte=row*4+(k%4), field=(k/4)%4` を使っている (§2.6 の確認) ので、Q2_0 が実機で通っているなら差分は「2-bit コードの値の割当」と「vsub 1」に絞られる。

## 7. 質問 (Vibe / 所有者へ)

1. 端末を host に接続する予定時刻。今回は 16:16 と 16:26 の 2 回確認していずれも不在 (Tailscale も offline, last seen 約 14:20)。
2. ngl の初期値を 44 でよいか。**block_count は 65** なので 44/65 (指示書の「64層」前提と 1 層ずれる)。重み tiled 6.79 GiB + KV で、Phase 84 の IQ2_S 27B 9.26 GB より小さいので 44 から始める方針は維持するが、確認だけ。
3. `--min-mem` を 8 GB で置いた (§3 step 5)。プロジェクト規定があれば差し替える。
4. repack 時間計測のための 1 行ログ (§2.5) を branch に入れてよいか。入れない場合、repack 時間は context 生成時間に埋もれて分離できない。

## 8. 成果物と状態

| 物 | 場所 |
| --- | --- |
| 計測 script | `iq2s-device-test/continuations/c89/` (`p89_probe.sh`, `p89_push.sh`, `p89_info.sh`, `p89_cleanup.sh`, `p89_tbo.sh`, `p89_bench.sh`, `p89_bench1.sh`, `p89_load.sh`, `p89_evid.sh`, `p89_diag.sh`) |
| GGUF 監査 | `iq2s-device-test/continuations/c89/p89_gguf_shapes.py` |
| host 側 1 行ログ | `ggml/src/ggml-hexagon/ggml-hexagon.cpp` |
| 本報告書 | `iq2s-device-test/continuations/c89/phase89-report.md` |

ブランチ `codex/c88-tq10-tiled` の構成:

- 機能コミット `6b5f33c44` (Phase 88 の tiled kernel)
- 計測用 1 行ログ `d8f158195` (Phase 89、§2.5)
- その次が本報告書と c89 の script 一式 (ブランチ tip)
