# W1 terminal deployment and HTP offload A/B report

- 発行: 2026-12-19 (Vibe)
- 実施: DSH
- 判定: Vibe (未判定)
- ブランチ: `codex/llada-w0-arch`
- W1 基準 HEAD: `10ebe9c19ebe75c6077022451a38ce04c9af39e1`
- 作業ツリー: `D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0`
- 端末: NX741J (`PQ85A01-UN`, Android 16, arm64-v8a)

## 0. 結論

W1 の主目的である host から端末へのデプロイ、Q4_0 の CPU baseline、HTP offload A/B/A は完遂した。有効な A/B/A は 1 gate session で成功し、全 run で `peak VmSwap = 0 KiB`、rc 0 だった。

- CPU baseline 3 run の中央値: 内部生成時間 66,484.87 ms、実効 forward あたり 7,387.21 ms、プロセス起動込み wall 73,920 ms。
- HTP A 3 run の中央値: 内部生成時間 1,566.04 ms、実効 forward あたり 174.00 ms、プロセス起動込み wall 10,260 ms。
- 速度差: 中央値どうしで内部時間 42.45 倍、プロセス wall 7.20 倍。A/B/A 内の CPU B 63,066.58 ms とも整合する。1 応答 (gen 32, steps 16) の実測 wall は HTP 約 10.26 秒、CPU 約 73.92 秒。
- ただし **数値・自然性は一様に PASS ではない**。math gen32 の最終 token 列は CPU/HTP で一致したが、中間 `step_tokens` と `greedy_selections` は一致しなかった。64-token sanity では HTP math が崩壊し、同じ Q4_0 の CPU arm は崩壊しなかったため HTP 起因の残差が見える。chat は CPU/HTP とも語が崩れる。
- 以上より DSH は総合を **PARTIAL** とする。速度は W2 へ渡せるが、W2 の品質ゲートは HTP 数値差を織り込む必要がある。GO/NO-GO は Vibe 判定。

## 1. 安全ゲートと実機環境

端末操作はすべて `D:\npu-gate\gate.sh` 経由で実施した。`--project llada`、最初の deploy / CPU baseline は `--min-mem 7`。メモリ不足後の A/B/A 再試行と CPU math64 再試行は `--min-mem 8` とした。`--timeout` は一度も使っていない（待機は gate 自身のブロックで行った）。

### 1.1 serial と adb

- `NPU_ADB=D:/android-sdk/platform-tools/adb.exe` (adb 37.0.3)。
- W1 指示の `192.168.55.15:5555` への `adb connect` は timeout した。
- gate 内の `adb devices -l` に実際にいた NX741J は `192.168.55.12:5555`、`product:PQ85A01-UN model:NX741J`。以後は `NPU_ADB_SERIAL=192.168.55.12:5555` に固定。
- 同じ一覧に `CB5A22PW8X` (Sony `z3tcw`) もいたが、`-s` で NX741J 以外には一切触っていない。
- 記録: [w1-gate-bootstrap.log](evidence/w1-gate-bootstrap.log), [w1-gate-memory-probe.log](evidence/w1-gate-memory-probe.log)

### 1.2 gate 状態の例

有効な A/B/A セッション内の status:

```text
== NPU gate status 2026-12-19 23:16:34 ==
lock:   HELD project=llada pid=140 since=2026-12-19 23:16:34 age=1s src=heartbeat
token:  llada pid=140 at=2026-12-19 23:16:34
mem:    MemAvailable=10 GB (10647496 kB)
```

終了後の status:

```text
== NPU gate status 2026-12-19 23:48:41 ==
lock:   free
token:  (none)
mem:    MemAvailable=9 GB (9643780 kB)
```

全 gate ログには、lock 取得 1 秒後の `gate status` を撮って `project=llada` を grep で assert した出力を残した。共有ロック待ちは複数回発生した（`c89` / `tq1_0` の bench 中）が、`--timeout` を付けずに待ち、gate の exit 74/75 はなかった。記録: [w1-gate-status-after.log](evidence/w1-gate-status-after.log), 全 `evidence/w1-gate-*.log`。

### 1.3 実行環境

- 端末 Uptime 457,174,994 s、端末 serial `324753221196`。
- 画面は測定前に `input keyevent KEYCODE_WAKEUP` で Awake にし、`svc power stayon true` と `screen_off_timeout=1800000` で維持した。測定終了後に timeout を 30000 へ戻し、stay-on を 0 へ戻した。
- 周波数 cap は撮影時 `cpu0=3,628,800 kHz`, `cpu4=3,628,800 kHz`, `cpu7=4,608,000 kHz`。
- 前面/再生中のアプリは止めていない。メモリ確保のため `am kill-all` だけを、gate 内で前面フォーカスと再生状態を記録してから実行した。実行後もフォーカスと `PlaybackState {state=PLAYING}` が残っていることを確認した。
- 記録: [w1-gate-wake-screen.log](evidence/w1-gate-wake-screen.log), [w1-gate-free-memory.log](evidence/w1-gate-free-memory.log), [w1-gate-memory-context.log](evidence/w1-gate-memory-context.log), [w1-gate-finish.log](evidence/w1-gate-finish.log)

## 2. タスク I: Q4_0 量子化

host の既存 `build-w0` で `llama-quantize` をビルドし、同じ入力 BGUF から 2 回変換した。

```powershell
llama-quantize.exe D:\llada-w0\out\iLLaDA-8B-Instruct-BF16-run1.gguf `
  D:\llada-w0\out\q4_0\iLLaDA-8B-Instruct-Q4_0-run1.gguf Q4_0 16
llama-quantize.exe D:\llada-w0\out\iLLaDA-8B-Instruct-BF16-run1.gguf `
  D:\llada-w0\out\q4_0\iLLaDA-8B-Instruct-Q4_0-run2.gguf Q4_0 16
```

| 項目 | run1 | run2 |
|---|---:|---:|
| ファイルサイズ | 4,454,448,640 B | 4,454,448,640 B |
| SHA256 | `fb09e167e754c594972bdc2d92a16ac38e2fe6fdab3c7757344b2d4309a87e6f` | 同上 |
| テンソル数 | 290 | 290 |

2 回の SHA256 は一致した。量子化ログは model 14525.02 MiB (16.0006 BPW) -> quant 4242.12 MiB (4.6731 BPW)。1 run 約 60 秒。

テンソル型は `Q4_0=224`, `F32=65`, `Q6_K=1`。`Q6_K` は `token_embd.weight` 1 個で、plain `Q4_0` 変換の既定挙動をそのまま使った（`--pure` は使っていない）。290 テンソル、40 metadata は W0 BF16 と同じ。`mask_token_id=5`, `eos_token_id=2`, `bos_token_id=0`, `padding_token_id=1`, `seperator_token_id=6`, `head_count_kv=8` も W0 と一致。

host の Q4_0 math を凍結条件で 1 回生成した:

```powershell
llada-token-probe.exe -m D:\llada-w0\out\q4_0\iLLaDA-8B-Instruct-Q4_0-run1.gguf `
  -p <math prompt> -ngl 0 -t 16 -c 128 -b 64 -ub 64 `
  --diffusion-block-length 32 --diffusion-steps 16 --diffusion-algorithm 4 `
  --temp 0 --top-k 0 --top-p 1.0 --seed 1234 --diffusion-greedy
```

生成 32 token の SHA256 は `8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6` で、BF16 host の math 参照と完全一致した。崩壊はない。

記録: [w1-quantize-run1.log](evidence/w1-quantize-run1.log), [w1-quantize-run2.log](evidence/w1-quantize-run2.log), [w1-q4-hashes.json](evidence/w1-q4-hashes.json), [w1-q4-archfacts.json](evidence/w1-q4-archfacts.json), [w1-q4-archfacts.md](evidence/w1-q4-archfacts.md), [w1-q4-host-math32.json](evidence/w1-q4-host-math32.json), [w1-q4-host-math32.log](evidence/w1-q4-host-math32.log)

## 3. タスク J: Android arm64 / Hexagon ビルド

Phase 62 §9.1 の SDK CMake recipe をそのまま使った。source は probe の既存 CMake project にし、`add_subdirectory` で llama.cpp root をビルドして `llama-diffusion-cli` と `llada-token-probe` を同一 build tree に入れた。configure は exit 0。

```powershell
$sdkcmake = C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\cmake-3.28.3-windows-x86_64\bin\cmake.exe
& $sdkcmake -S D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0\llada-htp\phase00-host\probe `
  -B D:\llada-w0\build-w1-android -G Ninja `
  -DCMAKE_TOOLCHAIN_FILE=D:/android-sdk/ndk/29.0.14206865/build/cmake/android.toolchain.cmake `
  -DHEXAGON_SDK_ROOT=C:/Qualcomm/Hexagon_SDK/6.6.0.0 `
  -DHEXAGON_TOOLS_ROOT=C:/Qualcomm/Hexagon_SDK/6.6.0.0/tools/HEXAGON_Tools/19.0.07 `
  -DPREBUILT_LIB_DIR=toolv19_v81 -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 `
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_HEXAGON=ON -DGGML_OPENMP=OFF `
  -DGGML_LLAMAFILE=ON -DGGML_CPU_REPACK=ON -DGGML_NATIVE=OFF `
  -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm
& $sdkcmake --build D:\llada-w0\build-w1-android `
  --target ggml-cpu ggml-hexagon htp-v81 llama-diffusion-cli llada-token-probe -j 12
```

configure ログで `Checking for ARM features ... -march=armv8.6-a+dotprod+i8mm`、`HAVE_DOTPROD - Success` を確認。CMakeCache の `GGML_CPU_ARM_ARCH` も同値。build は `[168/168]` で exit 0、`llama-diffusion-cli` 1,369,584 B と `llada-token-probe` 1,574,624 B が生成された。probe も Android でビルドできたので CLI 代替は不要だった。

**sdot guard**: NDK 29 の `llvm-objdump -d --no-show-raw-insn` で `D:\llada-w0\build-w1-android\bin\libggml-cpu.so` を走査し、`\bsdot\b` の行数 **1,120** を数えた（0 ではない）。この数は W0 後の r84 baseline と同値。

記録: [w1-android-configure.log](evidence/w1-android-configure.log), [w1-android-build.log](evidence/w1-android-build.log), [w1-cmake-cache-fields.txt](evidence/w1-cmake-cache-fields.txt), [w1-sdot.txt](evidence/w1-sdot.txt)

## 4. タスク K: デプロイと CPU baseline

### 4.1 デプロイ

`--min-mem 7` の gate 内で、端末の `/data/local/tmp/llada/` に bin, lib, prompts, models を作り、4.6 GB のファイル群を push した。ストレージは push 前 `Available 8,575,232 kB` (99%)、push 後 `4,075,256 kB` (100%)。端末側の `sha256sum` と host manifest の 14 ファイルはすべて一致。`llama-diffusion-cli --list-devices` は exit 0 で `HTP0: Hexagon` を返した。

```
/data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q4_0.gguf
  sha256 fb09e167e754c594972bdc2d92a16ac38e2fe6fdab3c7757344b2d4309a87e6f
```

記録: [w1-gate-deploy.log](evidence/w1-gate-deploy.log), [w1-gate-verify-deploy.log](evidence/w1-gate-verify-deploy.log), [w1-gate-verify-deploy3.log](evidence/w1-gate-verify-deploy3.log), [w1-runtime-manifest.json](evidence/w1-runtime-manifest.json)

### 4.2 測定コマンドと結果

凍結条件は prompt math 32 token、gen 32、block 32、steps 16 (steps/block=8)、algorithm 4、greedy、temp 0、seed 1234、`-ub 64`、`-c 128`。端末の probe は model load から生成終了までを 1 回の gate で包み、stdout の probe JSON を pull した。

```powershell
# CPU baseline は 3 run。ngl=0, steps=16, ub=64, math prompt
gate with --project llada --min-mem 7 -- <gate script>
# gate script 内:
adb -s 192.168.55.12:5555 shell "sh /data/local/tmp/llada/bin/run-probe-device.sh cpu_r1 0 16 64 math"
```

| run | ngl | 内部 total (ms) | 実 forward 数 | 1 forward (ms) | 起動込み wall (ms) | peak VmSwap (kB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu_r1 | 0 | 65,094.67 | 9 | 7,232.74 | 72,550 | 0 |
| cpu_r2 | 0 | 70,244.05 | 9 | 7,804.89 | 78,170 | 0 |
| cpu_r3 | 0 | 66,484.87 | 9 | 7,387.21 | 73,920 | 0 |
| **中央値** | 0 | **66,484.87** | 9 | **7,387.21** | **73,920** | **0** |

`internal total` は CLI が出力する `total time`、`wall` は runner が `/proc/uptime` で測ったプロセス起動から終了まで。CLI の表示する `time per step` は `steps=16` で割るが、実際の forward は 9 回（8 step + block boundary の empty-step 1 decode）なので、上の「1 forward」は `total_time / 9`。`time per step` の表示値を単純に採ってはいけない。

3 run の生成 token 列は完全一致し、SHA256 はすべて `8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6`。host Q4_0 の math32 と同じ。MemAvailable は中央値で 10,068,708 kB -> 9,867,120 kB、`pswpout` 増分は run1=0, run2=3,330 pages, run3=0。CPU baseline 3 run はすべて `peak_swap_kb=0`。

記録: [w1-gate-cpu-baseline.log](evidence/w1-gate-cpu-baseline.log), [cpu_r1.json](evidence/results/cpu_r1.json), [cpu_r1.log](evidence/results/cpu_r1.log), [cpu_r1.metrics.txt](evidence/results/cpu_r1.metrics.txt), [cpu_r2.json](evidence/results/cpu_r2.json), [cpu_r3.json](evidence/results/cpu_r3.json)

## 5. タスク L: HTP offload A/B/A

### 5.1 有効な A/B/A

3 回の HTP (`-ngl 33`) -> 1 回の CPU (`-ngl 0`) -> 1 回の HTP (`-ngl 33`) を、**同一の gate 取得 1 回**（lock acquired 23:24:02 -> released 23:26:53）で実行した。全 5 run は rc 0、`peak_swap_kb=0`、token はすべて `8a24...`。

| run | ngl | 内部 total (ms) | 1 forward (ms) | 起動込み wall (ms) | MemAvailable before -> after (kB) | peak VmSwap (kB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| aba_htp_r1 | 33 | 1,607.57 | 178.62 | 11,260 | 10,684,828 -> 10,640,120 | 0 |
| aba_htp_r2 | 33 | 1,566.04 | 174.00 | 10,260 | 10,626,100 -> 10,554,092 | 0 |
| aba_htp_r3 | 33 | 1,485.98 | 165.11 | 9,210 | 10,572,200 -> 10,409,420 | 0 |
| aba_cpu (B) | 0 | 63,066.58 | 7,007.40 | 71,070 | 10,405,648 -> 10,368,808 | 0 |
| aba_htp_r4 | 33 | 1,444.01 | 160.45 | 9,210 | 10,518,660 -> 10,481,432 | 0 |
| **HTP A 中央値** | 33 | **1,566.04** | **174.00** | **10,260** | 10,626,100 -> 10,554,092 | **0** |

- 内部時間で HTP A 中央値 / CPU B = **40.27x**。HTP 後 A (r4) / CPU B = 43.67x。CPU baseline 中央値 / HTP A 中央値 = 42.45x。起動込み wall で CPU baseline / HTP A = 7.20x（73,920 / 10,260 ms）。
- A-B-A の再現: A 3 回は 1,607.57 / 1,566.04 / 1,485.98 ms、B 後の A は 1,444.01 ms。A ばらつきは約 8%。
- 1 応答 (gen 32, steps 16) の実測 wall 見立て: HTP 約 10.26 秒（model load/HTP 初期化込み; 内部生成は 1.57 秒）、CPU 約 73.92 秒（load 込み; 内部生成 66.48 秒）。数十秒/応答の目標に対して、速度面の材料は出た。
- `pswpout` 増分は valid の全runで最大 6,719 pages (約 26 MiB)。ただしこのページ値は全 system の増分で、比較対象は per-process `peak VmSwap=0` を swap guard に使った。

### 5.2 splits と CPU fallback

`-ngl33` の smoke に `GGML_SCHED_DEBUG=2` と `-v` を付けて scheduler dump を取った（この verbose run の token も `8a24...`、内部 total 1,633.31 ms。性能表には使わない）。結果:

```text
load_tensors: offloaded 33/33 layers to GPU
backend_ptrs.size() = 2
sched_reserve: graph: nodes = 937, splits = 1, input objects = 4, input tensors = 7
## SPLIT #0: HTP0 ...
```

graph splits = **1**、全 node が HTP0、CPU node 行は 0。CPU へ落ちた層はない。`-ngl33` はそのまま成功したので ngl 境界 (33 -> 28 -> 24) の探索は不要だった。

記録: [w1-gate-htp-aba2.log](evidence/w1-gate-htp-aba2.log), [w1-gate-htp-splits.log](evidence/w1-gate-htp-splits.log), [w1-htp-splits.txt](evidence/w1-htp-splits.txt), [w1-htp33_smoke.log](evidence/results/htp33_smoke.log), [w1-htp33_smoke_verbose.log](evidence/results/htp33_smoke_verbose.log), [w1-summary.json](evidence/w1-summary.json)

### 5.3 rpcmem とメモリの扱い

この kernel の `/proc/meminfo` には rpcmem/rpc/ion/dmabuf の明示カウンタが無く、`/sys/kernel/debug/dma_buf` も存在しなかった。確認できたのは `CmaTotal=696,320 kB`, `CmaFree=224,308 kB` 程度。**rpcmem 使用量の直接値は取得できない**ため、メモリ指標は per-run `MemAvailable` 前後、self `VmSwap`、global `pswpout` で記録した。MemAvailable は前に計測した 5.8 GB が低く、gate の `--min-mem 7` にわずかに届かなかったため、gate 内で `am kill-all` を実行して 9 GB 台へ戻している（前面・再生中アプリは継続を確認）。

### 5.4 破棄した最初の A/B/A

最初の `--min-mem 7` A/B/A は、HTP 3 run と最後の HTP は swap 0 だったが、**中間 CPU run の `peak_swap_kb=2,743,552` (2.62 GiB)**、pswpout 増分 783,527 pages (約 3.0 GiB) で、1 GiB/run の swap guard に違反した。内部 total も 84,014.89 ms で、正常 CPU より遅かった。この A/B/A 全体は比較に使わず破棄した。ゲートで `am kill-all` を再実行し、`--min-mem 8` で同じ 5 系列を一括再取得したものが §5.1 の valid な結果である。最初の試行の log は [w1-gate-htp-aba.log](evidence/w1-gate-htp-aba.log) に残る（後の retry に同じ result file 名が上書きされたため、数値は gate log の記録を使う）。

## 6. タスク M: HTP/CPU 数値一致と sanity

### 6.1 HTP/CPU の token 一致

凍結条件 math32 の final `output_tokens` は CPU baseline 3 run と HTP A/B/A 4 run の **すべてで bit 一致** した（SHA256 `8a24...`）。host Q4_0 とも一致。

しかし **中間状態は bit 一致しない**。HTP と CPU の `step_tokens` は step 3 の selection 後から異なり、`greedy_selections` も一致しない。最初の差:

- step 2 の selected set は同じだが選択順が異なる。step 3 では CPU が position 47 (token 520) を、HTP が position 48 (token 348) を選び、state_after が分岐する（`step_tokens[4]` の diff は pos47: CPU 520 / HTP 5、pos48: CPU 5 / HTP 348）。
- 分岐候補の数値: CPU pos47 top1 21.260025, top2 18.1170006 (gap 3.1430244), confidence 0.9140625。HTP pos48 top1 18.8556538, top2 15.8486233 (gap 3.0070305), confidence 0.8828125。HTP の同 pos47 confidence 0.875、CPU の同 pos48 confidence 0.88671875。HTP/CPU の微妙な数値差で greedy の同点近傍が入れ替わっている。
- HTP は step 3 後と step 4 後の state が CPU と違うが、後続で同じ token 集合へ収束し、**最終列は一致する**。

したがって「生成 token 列の bit 一致」は yes（final 出力）だが、「全 step の出力 token id が一致」は no。W2 の品質・再現性評価では、final token だけでなく step trajectory も比較する必要がある。

JSON: [w1-comparison-summary.json](evidence/w1-comparison-summary.json), [cpu_r1.json](evidence/results/cpu_r1.json), [aba_htp_r1.json](evidence/results/aba_htp_r1.json), [aba_htp_r2.json](evidence/results/aba_htp_r2.json), [aba_htp_r3.json](evidence/results/aba_htp_r3.json), [aba_htp_r4.json](evidence/results/aba_htp_r4.json)

### 6.2 64-token sanity

HTP `-ngl33` で、math/chat は `-ub 96 --diffusion-steps 24`（steps/block 8）、code は `--diffusion-steps 48`（steps/block 16）を実行した。同じ Q4_0 を CPU `-ngl0` でも math/chat に実行して切り分けた。

| prompt | arm | steps/block | 結果 | 生成 64 token SHA256 |
| --- | --- | ---: | --- | --- |
| math | HTP | 8 | **崩壊**。正しい `17 + 25 is 42` の後に `the` を反復 | `a209b60679b5389603676b8d34c91a4bef149c7d8e749d7a53c2f33307e6a690` |
| math | CPU | 8 | 崩壊なし。途中に語の乱れ `Let17` はあるが内容は一貫 | `026e3de52fc90037a110292a9315d3b7abfa1f53d695e09d5c1a73750fde29ee` |
| chat | HTP | 8 | 語の崩れと `Let, no, Let'sHello` の混乱。明瞭な `the` 反復はないが clean ではない | `4adf8b8fa454d74e3c79bd579a46011955710ee90cbac2cdadf3d0728be7475d` |
| chat | CPU | 8 | 語の崩れ（`sentenceent`, `Maybe'say`）あり。HTP と同一でない | `cf10f8176edda52240daf46820d7ecfa0efd7025b0ce797fd360f481feb07e29` |
| code | HTP | 16 | 崩壊なし。`def add(a, b):` への一貫した推論 | `49959d00d26037497a01c499bacd032fd8cdde1c312d9f05f7858dcf4aa22c00` |

- **math は同じ Q4_0 の CPU arm がよいので HTP 起因の残差**と判定できる。chat は CPU arm も語が崩れており、Q4_0 の影響と HTP の数値差が混在する。HTP math64 は step 1 の selection で CPU と分岐する（CPU `[36,39,38,40]` vs HTP `[36,38,37,39]`、初の state_after 差は step1 後、first final diff index 55)。chat64 は step 2 で分岐（first final diff index 41）。
- HTP の math64/chat64/code64 の `peak_swap_kb` はすべて 0、rc はすべて 0。CPU chat64 も swap0。**CPU math64 の初回は `peak_swap_kb=1,310,976` で swap guard 違反のため破棄し、`am kill-all` 後の再実行で swap0 の結果を得た**。再実行は同じ SHA256 `026e...` を再現した。
- W0.1 の BF16 host では math64/chat64 が崩壊していなかったので、少なくとも math の 64-token 崩壊は BF16 の元モデルではなく、HTP arm の数値差に起因する。
- code は steps/block 16 で HTP でも崩壊しない。steps/block 8 の math/chat 崩壊は HTP の数値差を長 series で蓄積した結果と見るのが自然。W2 の品質ゲートは本番長さを含める必要がある。
- 任意の q6_K 再変換は実施していない（W1 の範囲では Q4_0 の速度 A/B を優先し、任意項目のため）。

記録: [sanity_math64.log](evidence/results/sanity_math64.log), [sanity_math64.json](evidence/results/sanity_math64.json), [sanity_chat64.log](evidence/results/sanity_chat64.log), [sanity_code64.log](evidence/results/sanity_code64.log), [sanity_cpu_math64.log](evidence/results/sanity_cpu_math64.log), [sanity_cpu_chat64.log](evidence/results/sanity_cpu_chat64.log), [w1-gate-sanity2.log](evidence/w1-gate-sanity2.log), [w1-gate-sanity-cpu.log](evidence/w1-gate-sanity-cpu.log), [w1-gate-sanity-cpu-math-retry.log](evidence/w1-gate-sanity-cpu-math-retry.log)

## 7. 失敗・逸脱・負の結果（自己申告）

すべて gate 経由であり、端末外の adb 操作はしていない。以下は解析に含めなかった試行も省略せず残す。

1. 最初の gate bootstrap は MSYS bash の PATH に adb が無く `rc=127`。gate は取得・解放され、端末操作は実行されていない。以後 `NPU_ADB` を明示した。
2. 指示の TCP `192.168.55.15:5555` はタイムアウト。実際の NX741J は `192.168.55.12:5555` で、他に Xperia がいた。`NPU_ADB_SERIAL` で NX741J に固定した。
3. 最初の mem は 5.8 GB で `--min-mem 7` に不足。ゲート内で foreground と再生状態を確認し、`am kill-all` のみ実行して 9 GB 台にした。前面アプリと PLAYING は継続を確認。
4. host の時刻が 20:14 -> 21:35 に飛び、Q4_0 の 2 回目 quantize が途中で `D:` への書き込みエラーで失敗。出力は残っていなかった。21:35 に再実行し、成功した run2 は run1 と SHA256 一致。失敗時の log は成功リトライで上書きされた。
5. 最初の deployment は `MSYS_NO_PATHCONV=1` の下で adb に `/d/...` の local path を渡して stat error。Windows 形式へ直して再実行し、4.45 GB の model を再送した（この push は約 1 時間）。端末側 SHA256 比較の初回は adb shell の CR が末尾に残り false mismatch になった。`tr -d '\r'` で再比較して 14 ファイルすべて PASS。場所・比較の誤りで、データ自体は最初から正しい。
6. CPU baseline の結果 pull で local 宛先を `/d/...` のまま adb に渡して失敗。run は rc 0 で端末に残っており、正しい path で後から 9 ファイルを pull した（結果の再取得であり再測定ではない）。
7. screen は最初 Dozing だった。`KEYCODE_WAKEUP`, `wm dismiss-keyguard`, `svc power stayon true`, `screen_off_timeout=1800000` で Awake を維持。完了後 `screen_off_timeout=30000` と stayon false に戻した。元の `stay_on_while_plugged_in` は設定前の値を記録していない。設定前は未取得、実行中は 15、終了後 0 に戻した。
8. 最初の sanity は runner が `-b 64` を固定したまま `-ub 96` を渡したため `common.cpp get_sub_batch: failed to add token 5 at index 64 (error -1, n=96)` で rc 134（SIGABRT）。runner を `-b "$UB"` に修正して再実行し、成功した。
9. 最初の A/B/A は CPU B の `peak_swap_kb=2,743,552` と pswpout +783,527 pages で swap guard 違反、全体を破棄。`am kill-all` と `--min-mem 8` の再試行で swap0 を得た。最初の JSON は retry に上書きされたが gate log には数値が残る。
10. CPU math64 sanity の最初の成功 run は `peak_swap_kb=1,310,976` で swap guard 違反、破棄。再実行で `peak_swap_kb=0`、同じ token hash を再現。最初の結果は `sanity_cpu_math64_invalid_swap.*` に残した。
11. `--min-mem 7` の A/B/A はメモリ不足では無かったが swap を起こした。`--min-mem 8` 再試行も一度 gate の memory 条件通過後に有効。gate の待機中に他プロジェクト (`c89`, `tq1_0`) の利用が複数あり、すべて gate の block 待ちで解消した。exit 74/75 はなかった。
12. `rpcmem` の直接カウンタは無く、CmaFree などしか取れなかった。これは「測定していない」と明記し、MemAvailable / VmSwap / pswpout で代替した。
13. W1 中に `examples/` / `common/` / `src/` / `ggml/` のコード変更はしていない。追加は `llada-htp/phase01-terminal/` のレポート・evidence・測定スクリプトのみ（input prompt text は既存 JSON から生成）。既存の 01/02 host 報告書は触っていない。

## 8. W2 への引き継ぎ

- 速度: W1 の有効な凍結条件では HTP の 1 forward は約 0.174 s、gen32 の内部生成 1.566 s、起動込み 10.26 s。CPU は 7.387 s/forward、66.48 s、73.92 s。約 42x (内部) / 7.2x (wall) は「数十秒/応答」に対して強い GO 材料。
- ただし数値: gen32 最終 token は一致するが step trajectory は step 3 で分岐する（top-2/comparator 近傍の差）。final token 一致だけを数値ゲートにしない。
- 64-token で HTP math が崩壊し、CPU 同じ Q4_0 は崩壊しない。W2 の品質ゲートは math/chat の 64-token 以上を含め、HTP/CPU の step trajectory と final token を別々に判定する。
- 本命の量子化型は未決定。Q4_0 は速度 A/B 専用の暫定であり、品質の本命ではない。Q6_K の再変換は W1 では任意のため未実施。
- 分割数: `splits=1`, `offloaded 33/33`, CPU fallback 0。Q4_0 8B は -ngl33 で収まり、ngl を下げる必要はなかった。
- 再現: branch HEAD `10ebe9c19` のコード、W1 scripts, `D:\llada-w0\build-w1-android` のバイナリ、`D:\llada-w0\out\q4_0\iLLaDA-8B-Instruct-Q4_0-run1.gguf`。詳細コマンドは §4-6 と scripts。

## 9. コミット範囲

- 追加: `llada-htp/phase01-terminal/03-terminal-ab.md`
- 追加: `llada-htp/phase01-terminal/evidence/` 配下
- 追加: `llada-htp/phase01-terminal/scripts/` 配下
- コード変更なし（examples/diffusion は `10ebe9c19` のまま）。

最終コミット・push は Vibe が GitHub 上で範囲確認できるよう、このファイルと同じ branch に載せる。
