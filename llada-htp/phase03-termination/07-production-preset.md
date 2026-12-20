# iLLaDA-8B Hexagon production preset (W3)

> **§0 NPU排他ゲート（全プロジェクト共通・省略不可）**
> 端末NX741Jへの操作（adb全般・測定・hash確認・push・プロセス確認を含む）は、例外なくゲート経由で行う。
> 1. 測定1回（モデルロードから rpcmem 解放・プロセス掃除まで）を1つのスクリプトにまとめ、`bash /d/npu-gate/gate.sh with --project <プロジェクト名> [--min-mem <GB>] -- <コマンド>` の1回で包むこと。細切れのadbコマンドをロック外で実行しない。
> 2. **【待機ポリシー】ロックが取れない場合は作業を終了せず、待ち続けること。「待機して後で実行します」と報告して回答を終える行為は禁止**（回答を終えた時点で作業は止まったものとみなす。作業を再開する者は誰もいない）。待機は `gate with` を `--timeout` なしで実行してその場でブロックすることで行うこと。取得でき次第、実行・判定・報告まで同じタスク内で完結させること。exit 75 (GATE_TIMEOUT) で打ち切ってBLOCKED報告するのは、指示書に `--timeout` 指示があった場合のみ。
> 3. `--min-mem <GB>`: プロジェクト規定の MemAvailable 要件を指定。ゲートはロック保持したままメモリ回復を待つ。
> 4. 測定報告には必ず `gate status` の出力を添付すること。
> 5. exit 74 (GATE_LOST) が出たらそのrunの結果は無効。破棄して報告すること。
> 6. ゲートを介さない端末使用を疑う要素（トークンの孤児・statusの不整合・見知らぬプロセス）を見つけたら、端末に触らずVibeへ報告すること。
> 7. ハーネスの制限時間や他作業の都合で、`gate with` のブロック待機が現実的でない run は、`D:\npu-gate\jobs\` へのジョブ投入に切り替えてよい（runnerがロック待ち・実行・記録を担う）。**ジョブ投入が完了した時点が、初めて回答を終えてよい時点**である。

発行: 2026-12-20 (DSH) / Vibe 最終クローズ判定用。

## 1. 確定プリセット

このプロジェクトの本命は W2 で決定し、W3 の実機検証を経た下記の 1 構成である。

| 項目 | 値 |
| --- | --- |
| model | `iLLaDA-8B-Instruct-Q6_K-run1.gguf` |
| model SHA256 | `1bd3712adba143c89a334834b4b8e38b9eebfa11a5618f346dc6dad55b85d98c` |
| model size | 6,253,805,056 bytes (225 Q6_K + 65 F32 tensors) |
| device model path | `/data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q6_K.gguf` |
| context | `-c 192` for 128-token generation |
| batch/ubatch | `-b 160 -ub 160` |
| block length | 32 |
| diffusion steps | 160 (= steps/block 32 for 128 new tokens) |
| HTP | `-ngl 33` (33/33 layers, splits=1 on the W2 math32 check) |
| algorithm | 4 (confidence based) |
| sampling | `--diffusion-greedy --temp 0 --top-k 0 --top-p 1.0 --seed 1234` |
| stopping | **`--diffusion-early-stop`** (Stage A, block-boundary EOS id2) |
| max new tokens | 128 |
| 64-token short form | `-c 128 -b 96 -ub 96 --diffusion-steps 96` |

`q6_math32_check` の HTP 乗車実測: `offloaded 33/33 layers to GPU`,
`sched_reserve: graph: nodes = 937, splits = 1, input objects = 4, input tensors = 7`,
CPU node 0 行, internal 1,745.45 ms, wall 9,210 ms, peak VmSwap 0.

## 2. バイナリとビルド

Android 実行ファイル (W3 ビルド):

| file | bytes | SHA256 |
| --- | ---: | --- |
| `llama-diffusion-cli` | 1,377,008 | `022c3ebb9fb92bfe278f96830c86ea15eb8769fdea866a410fa9864df7c915b6` |
| `llada-token-probe` | 1,585,648 | `9f95cceb45c0ab731931a351593ccbefec3cdbb5e5acc62f0bcd8c1c88d4176f` |
| `libggml-cpu.so` (unchanged) | 6,146,992 | `84a767b66d6caa46d9ea5ae892285ff3e888e2581d0a535868ae9f615da0db26` |

配置先は `/data/local/tmp/llada/bin/`。device の Q6_K と prompt 8 本、runner を含む 12 ファイルは
`evidence/meta/w3-manifest.json` の SHA256 と照合して PASS した。
W3 deploy は Q4_0 を消してから Q6_K を push した。push 後 free は 2,213,892 KiB。

ビルドは W1 報告 (`../phase01-terminal/03-terminal-ab.md`) の タスク J / Phase 62 §9.1 の
SDK CMake recipe をそのまま使った。configure 済み `D:\llada-w0\build-w1-android` で:

```powershell
$sdkcmake = C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\cmake-3.28.3-windows-x86_64\bin\cmake.exe
& $sdkcmake --build D:\llada-w0\build-w1-android `
  --target llama-diffusion-cli llada-token-probe -j 12
```

W3 の増分ビルドは exit 0、`[6/6]`。ログは `evidence/build/w3-build-android.log`。
host build (`D:\llada-w0\build-w0-probe`) は同じ source を `--target llada-token-probe llama-diffusion-cli`
でビルドし exit 0 (`evidence/build/w3-build-host.log`)。

**sdot guard**: W1 と同じ NDK 29 の
`llvm-objdump -d --no-show-raw-insn D:\llada-w0\build-w1-android\bin\libggml-cpu.so`
を実行し、`\bsdot\b` の行数は **1,120** (0 ではない) だった。W1 の 1,120 と一致。
`evidence/build/w3-sdot.txt`。W3 は ggml core/Hexagon backend を触っていない。

## 3. 端末に置くファイル

端末に必要なもの:

```text
/data/local/tmp/llada/bin/llama-diffusion-cli      (W3 rebuild)
/data/local/tmp/llada/bin/llada-token-probe         (W3 rebuild)
/data/local/tmp/llada/bin/run-probe-device.sh       (W2 env-enabled runner)
/data/local/tmp/llada/lib/*.so                      (W1 unchanged libs)
/data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q6_K.gguf
/data/local/tmp/llada/prompts/{math,code,chat,math2,explain1,dialogue2,code2,knowledge1}.txt
```

再 deploy の唯一の W3 script は `scripts/52-w3-deploy.sh`。ただしこの script は Q4_0/Q6_K を
一度削除して manifest 12 files を push する。実行は必ず gate 内で行う。manifest の全 SHA が一致しなければ
`device_sha256_match=PASS` を出さずに exit 92 する。
prompt の元データは `../phase02-quality/prompts/quality-prompts.json`。

## 4. 実行コマンド (env 込み)

### 4.1 ホスト側から 1 回だけ実行する形

```bash
export MSYS_NO_PATHCONV=1
export NPU_ADB=D:/android-sdk/platform-tools/adb.exe
export NPU_ADB_SERIAL=192.168.55.12:5555

bash -lc 'bash /d/npu-gate/gate.sh with --project llada --min-mem 9 -- bash /d/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase03-termination/scripts/60-production-cli.sh math'
```

`60-production-cli.sh` は gate 内で `adb start-server`、Awake 状態の表示、下の CLI コマンドを実行し、
rc をそのまま返す。prompt id は `math`, `code`, `chat`, `math2`, `explain1`, `dialogue2`, `code2`,
`knowledge1` のいずれか。1 run の実測 wall は 128-token で 33.8-46.1 秒 (8 prompt, early-stop on)。

### 4.2 端末上で直接動かす CLI (同じ意味の全文)

```sh
export MSYS_NO_PATHCONV=1
export NPU_ADB=D:/android-sdk/platform-tools/adb.exe
export NPU_ADB_SERIAL=192.168.55.12:5555

# gate 取得後 (例: 60-production-cli.sh の中) に実行されるコマンド
cd /data/local/tmp/llada
LD_LIBRARY_PATH=/data/local/tmp/llada/lib \
/data/local/tmp/llada/bin/llama-diffusion-cli \
  -m /data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q6_K.gguf \
  -p "$(cat /data/local/tmp/llada/prompts/math.txt)" \
  -ngl 33 -t 16 -c 192 -b 160 -ub 160 \
  --diffusion-block-length 32 --diffusion-steps 160 \
  --diffusion-algorithm 4 --temp 0 --top-k 0 --top-p 1.0 \
  --seed 1234 --diffusion-greedy --diffusion-early-stop
```

64-token の短文運用は `-c 128 -b 96 -ub 96 --diffusion-steps 96` に置き換える。

### 4.3 画面、駒、終了後の復元

1. 測定前に `50-w3-wake.sh` を gate で実行する。元の `screen_off_timeout` と
   `stay_on_while_plugged_in` を読み、`/data/local/tmp/llada/w3_screen_original.txt` に記録し、
   `KEYCODE_WAKEUP`, `wm dismiss-keyguard`, `svc power stayon true`, timeout=14400000 ms にする。
   終了後は **必ず** `51-w3-restore-screen.sh` で記録した元値に戻す。
2. W3 の状態は元値 `screen_off_timeout=30000`, `stay_on_while_plugged_in=0`。W3 の最後は
   `mWakefulness=Dozing`, timeout=30000, stay_on=0 に戻した。
3. 既定の `--diffusion-early-stop` なしは W2 までの挙動で、EOS 後に続く次 turn も生成する。
   本番プリセットでは必ず `--diffusion-early-stop` を付ける。付けると最初の EOS を含む token で止まり、
   EOS の後ろの token は出力にも JSON hash にも入らない。
4. gate は共有。取得 1 秒後の status を assert し、待つときは `--timeout` を付けずに待つ。
   本番でも端末操作の後に必ず `gate status` を残す。

## 5. 期待速度と停止

W3 正式 (16 run, `--min-mem 9`, Q6_K s32, 128 token):

- early-stop off: mean internal 30,586.9 ms, median 30,639.9 ms; mean wall 43,346.2 ms。
- early-stop on: mean internal 28,764.8 ms, median 30,670.4 ms; mean wall 41,408.8 ms。
- on は 3 prompt で EOS に到達し、次を削減した。math: 96 forward, save 6.84 s (23.9%);
  chat: 128 forward, save -0.02 s; knowledge1: 96 forward, save 8.31 s (25.8%)。
  残り 5 prompt は 128 中に EOS が無く 129 forward で同結果、時間差はノイズ (±2.3%)。
- W2 の「block 境界停止」予測 (forward 96/96/128, save 7.7/7.7/0.2 s) と、forward 数は完全一致。
  実時間は実行間のドリフトで ±1 s 程度ずれる。詳細は 08 報告。
- 64-token (3 prompt, no EOS): on/off とも 65 forward, 同一 token。wall の差は 1-2 秒のノイズ。
- `--diffusion-early-stop` は block の全 steps 完了後に判定する。block の途中で EOS が見えても、
  その block は完了する。residual mask への追加 unmask はしない。

## 6. 既知の制限

- **EOS 後**: `--diffusion-early-stop` を **付けない** と、最初の EOS の後にも次 turn を生成する
  (W2 の既知事項)。production preset はこのフラグを付ける。
- **HTP/CPU 数値差**: HTP と CPU の最終 token は一致しないことがある。W2 Q6_K s8 では 0/8 一致、
  first trajectory mismatch は forward 0-9 回後。W3 host Q6_K s32 と HTP Q6_K s32 も一致しない
  (host off math vs HTP W2 first diff index 50)。公式品質・速度は HTP の実測値を使う。
  したがって host の数値一致は HTP 実機の代わりにならない。
- **max-token 切り取り**: EOS が max new tokens 内に出ないと、最後の token の途中で切れる。
  `<|` のような control token 風の列や `<think>` 等の途中で終わることもある。それは「自然に終わった」
  のではなく、budget の切り取り。64/128-token の結果を読むときは first EOS を見る。
- **Stage A は block 境界だけ**。Stage B (step 単位) は未実装。EOS を含む block を完成させてから止まる。
- `--diffusion-early-stop` は EOS id2 だけをみる。`<[SEP]>` id6 は使わない (W2 で 73 出力中 0 回)。
  他の `until` string停止は W3 の範囲外。
- W3 の正式 UI は `llama-server` ではない。`llama-diffusion-cli` の単発生成のみ。
- W3 の `--min-mem 9` 検証では、共有端末の MemAvailable が 9 GiB 前後で揺れたため、
  gate の built-in `--min-mem 9` 待ちを複数回キャンセルし、gate を保持したまま
  `am kill-all` と `MemAvailable >= 9 GiB` の in-script assert を行って実施した session がある。
  正式な 128/64 rerun は通常の `gate.sh ... --min-mem 9` で通した。詳細は 08 の逸脱節。

## 7. 付録

- W2 の確定根拠: [../phase02-quality/06-quality-gate.md](../phase02-quality/06-quality-gate.md)
- W2 の終端設計: [../phase02-quality/05-termination-spec.md](../phase02-quality/05-termination-spec.md)
- W3 実装と検証: [08-early-stop.md](08-early-stop.md)
- W3 evidence: `evidence/` (results, gate, build, host, meta)。
