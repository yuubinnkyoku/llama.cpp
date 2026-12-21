# iLLaDA-8B Hexagon production preset (W4.1)

> **§0 NPU排他ゲート（全プロジェクト共通・省略不可）**
> 端末NX741Jへの操作（adb全般・測定・hash確認・push・プロセス確認を含む）は、例外なくゲート経由で行う。
> 1. 測定1回（モデルロードから rpcmem 解放・プロセス掃除まで）を1つのスクリプトにまとめ、`bash /d/npu-gate/gate.sh with --project <プロジェクト名> [--min-mem <GB>] -- <コマンド>` の1回で包むこと。細切れのadbコマンドをロック外で実行しない。
> 2. **【待機ポリシー】ロックが取れない場合は作業を終了せず、待ち続けること。「待機して後で実行します」と報告して回答を終える行為は禁止**（回答を終えた時点で作業は止まったものとみなす。作業を再開する者は誰もいない）。待機は `gate with` を `--timeout` なしで実行してその場でブロックすることで行うこと。取得でき次第、実行・判定・報告まで同じタスク内で完結させること。exit 75 (GATE_TIMEOUT) で打ち切ってBLOCKED報告するのは、指示書に `--timeout` 指示があった場合のみ。
> 3. `--min-mem <GB>`: プロジェクト規定の MemAvailable 要件を指定。ゲートはロック保持したままメモリ回復を待つ。
> 4. 測定報告には必ず `gate status` の出力を添付すること。
> 5. exit 74 (GATE_LOST) が出たらそのrunの結果は無効。破棄して報告すること。
> 6. ゲートを介さない端末使用を疑う要素（トークンの孤児・statusの不整合・見知らぬプロセス）を見つけたら、端末に触らずVibeへ報告すること。

（訂正記録: 初版は廃止済みの夜間キューjobs/への言及を条項7として載せていた。夜間キューは2026-12-05に廃止され§0原文は6条項のため、Vibeが2026-12-20に削除した。）

発行: 2026-12-22 (DSH) / Vibe 最終クローズ判定用。

## 1. 確定プリセット (W4.1: IQ4_XS 本命)

このプロジェクトの本命は W4 で速度候補として承認された IQ4_XS とし、W4.1 で
`--diffusion-early-stop` 併用の実機 prefix 一致を確認した。Q6_K は品質重視の代替。

| 項目 | 値 |
| --- | --- |
| model | `iLLaDA-8B-Instruct-IQ4_XS.gguf` |
| model SHA256 | `c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346` |
| model size | 4,294,016,512 bytes (290 tensors: F32 65 / IQ4_XS 188 / Q5_K 36 / Q6_K 1) |
| device model path | `/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf` |
| context | `-c 192` for 128-token generation |
| batch/ubatch | `-b 160 -ub 160` |
| block length | 32 |
| diffusion steps | 160 (= steps/block 32 for 128 new tokens) |
| HTP | `-ngl 33` (33/33 layers) |
| algorithm | 4 (confidence based) |
| sampling | `--diffusion-greedy --temp 0 --top-k 0 --top-p 1.0 --seed 1234` |
| stopping | **`--diffusion-early-stop`** (Stage A, block-boundary EOS id2) |
| max new tokens | 128 |
| 64-token short form | `-c 128 -b 96 -ub 96 --diffusion-steps 96` |
| min-mem for this model | `--min-mem 7` (IQ4_XS is 4.29 GB) |

IQ4_XS の W2 品質ゲート: W4 C2 で 128-token x 8 prompt x 3 run、8/8 natural、機械検出 0、
3 run hash 一致。W4.1 で early-stop off の出力は W4 C2 と全 token 一致した。

Q6_K は **品質重視の代替** (既存の W2/W3 実績):

| 項目 | 値 |
| --- | --- |
| model SHA256 | `1bd3712adba143c89a334834b4b8e38b9eebfa11a5618f346dc6dad55b85d98c` |
| model size | 6,253,805,056 bytes (225 Q6_K + 65 F32 tensors) |
| device path | `/data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q6_K.gguf` (別途 push が必要) |
| W3 128-token off | mean internal 30,586.9 ms, mean wall 43,346.2 ms (median wall 43,585 ms) |
| W3 128-token on | mean internal 28,764.8 ms, mean wall 41,408.8 ms (median wall 42,090 ms) |
| W3 min-mem | `--min-mem 9` |

## 2. バイナリとビルド

W4.1 はコード変更・再ビルドなし。ソースは `ebbc42508`、既定挙動は不変。
W4 で追加した任意の `--diffusion-step-skip` は既定 off で、本命構成では使わない。

W4.1 終了時の端末ファイル SHA256:

| file | SHA256 |
| --- | --- |
| `llama-diffusion-cli` | `022c3ebb9fb92bfe278f96830c86ea15eb8769fdea866a410fa9864df7c915b6` (W3 build) |
| `llada-token-probe` | `207f81d4f87c87e465846889d7fad070c701458fe4a018e4050f7d236664eddf` (W4 B1 build) |
| `run-probe-device.sh` | `f08f2f1b709ebb5e4116523588b2e94f5687bd73c22e37bc81cd8ab2adc7f637` |
| `libggml-cpu.so` | `84a767b66d6caa46d9ea5ae892285ff3e888e2581d0a535868ae9f615da0db26` |

- sdot guard: `llvm-objdump -d --no-show-raw-insn` の `\bsdot\b` 行数は **1,120**
  (`../phase04-speed/evidence/build/w41-sdot-20261222.txt`)。
- W4 B1 の host 既定 off 回帰は Q6_K math32 の hash `8a24eb62...` が W2 と一致。
- W4 B1 でビルドした Android CLI (`80f345d2...`) は展開せず、device CLI は W3 build のまま。
  W4/W4.1 の HTP 測定は `llada-token-probe` で行った。

## 3. 端末に置くファイル (W4.1 最終状態)

```text
/data/local/tmp/llada/bin/llama-diffusion-cli      (W3 build, hash above)
/data/local/tmp/llada/bin/llada-token-probe         (W4 B1 build, hash above)
/data/local/tmp/llada/bin/run-probe-device.sh       (hash above)
/data/local/tmp/llada/lib/*.so                      (W1 unchanged libs)
/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf
/data/local/tmp/llada/prompts/{math,code,chat,math2,explain1,dialogue2,code2,knowledge1}.txt
```

W4.1 の最終 model directory は IQ4_XS のみ。`iLLaDA-8B-Instruct-Q4_K_M.gguf` は preflight の
時点で既に存在せず、`rm -f` 後も不在を確認した (`Q4_K_M_absent`)。Q6_K も未配置。
prompt の元データは `../phase02-quality/prompts/quality-prompts.json`。

## 4. 実行コマンド

W4.1 の Task A は probe で 16 run 検証した。以下は IQ4_XS 用の CLI 直接実行形:

```sh
export MSYS_NO_PATHCONV=1
export NPU_ADB=D:/android-sdk/platform-tools/adb.exe
export NPU_ADB_SERIAL=192.168.55.12:5555
# gate 取得後 (例: bash /d/npu-gate/gate.sh with --project llada --min-mem 7 -- <script>)
cd /data/local/tmp/llada
LD_LIBRARY_PATH=/data/local/tmp/llada/lib \
/data/local/tmp/llada/bin/llama-diffusion-cli \
  -m /data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf \
  -p "$(cat /data/local/tmp/llada/prompts/math.txt)" \
  -ngl 33 -t 16 -c 192 -b 160 -ub 160 \
  --diffusion-block-length 32 --diffusion-steps 160 \
  --diffusion-algorithm 4 --temp 0 --top-k 0 --top-p 1.0 \
  --seed 1234 --diffusion-greedy --diffusion-early-stop
```

W3 の `60-production-cli.sh` は Q6_K path 固定なので IQ4_XS ではそのまま使わない。
W4.1 の実測 script は `../phase04-speed/scripts/32-w41-taska-earlystop-iq4xs-20261222.sh`。

画面は `../phase04-speed/scripts/31-w41-preflight-wake-20261222.sh` で元値を
`/data/local/tmp/llada/w4.1_screen_original_20261222.txt` に記録してから wake し、
`../phase04-speed/scripts/34-w41-final-state-restore-20261222.sh` で元値へ戻した。
W4.1 の記録元値は `screen_off_timeout=30000`, `stay_on_while_plugged_in=0`。

## 5. 期待速度 (W4.1, IQ4_XS s32, 128 token, same-session pair, n=8)

| mode | internal mean / median ms | wall mean / median ms | forward (3 EOS / 5 no-EOS) |
| --- | ---: | ---: | --- |
| off | 23,053.7 / 23,379.3 | 33,035 / 32,945 | 129 / 129 |
| on | 20,211.3 / 22,849.3 | 31,000 / 32,845 | 96,96,64 / 129 |

- tok/s wall median (actual output tokens): off 3.885, on 3.494.
- on EOS: math first EOS index66 -> 96 forward; chat 90 -> 96; knowledge1 57 -> 64.
  Forward count expected = `((first_eos // 32) + 1) * 32` (W3 definition); all matched.
- All 16 runs rc0, max peak_swap_kb 116,992 (off) / 54,528 (on), <1.5 GiB.
- on は off の first EOS までの prefix と token 完全一致、EOS 後の token は出力/hashにない。
- W4.1 minimum memory: preflight MemAvailable 4,565,464 kB -> cleanup 8,112,776 kB ->
  Task A gate start 7,793,696 kB (`--min-mem 7` passed).
- **25,000 ms 目標は未達**: on wall median 32,845 ms, mean 31,000 ms。
  off との short 化は EOS 3 本: math 4,383.0 ms (21.85%), chat 6,660.3 ms (28.06%),
  knowledge1 10,915.0 ms (49.26%)。W3 Q6_K の math 23.9% / knowledge1 25.8% と比較すると、
  IQ4_XS は EOS 位置が早く (math66, chat90, knowledge1 57)、knowledge1 は on 64 forward で大きい。
  no-EOS 5 本は同一 hash 129 forward、時間差はノイズ (-5.85% から +5.03%)。

## 6. 既知の制限

- **IQ4_XS の品質実績は 128-token ゲートまで**。256 token は未検証 (W2/W4 と同じ外挿の限界)。
- **EOS 後**: `--diffusion-early-stop` を付けないと最初の EOS の後にも次 turn を生成する。
  本番 preset は必ずこのフラグを付ける。W4.1 は on が off prefix と完全一致することを示した。
- **HTP/CPU 数値差**: HTP と CPU の最終 token は一致しないことがある。公式品質・速度は HTP 実測。
- **max-token 切り取り**: EOS が max new tokens 内に出ないと最後の token の途中で切れる。
- **Stage A は block 境界だけ**。Stage B (step 単位) は未実装。EOS を含む block を完成させて止まる。
- `--diffusion-early-stop` は EOS id2 だけをみる。`<[SEP]>` id6 は使わない。
- 正式 UI は `llama-server` ではない。`llama-diffusion-cli` / probe の単発生成のみ。
- `--diffusion-step-skip` は W4 の実験フラグで既定 off。本番構成では使わない。
- W4 の `--min-mem 9` / W4.1 の `--min-mem 7` など、メモリ条件と逸脱は W4/W4.1 の
  報告書と evidence を参照。

## 7. 付録

- W4 速度: [../phase04-speed/09-speed.md](../phase04-speed/09-speed.md)
- W4.1 IQ4_XS adoption: [../phase04-speed/10-iq4xs-adoption.md](../phase04-speed/10-iq4xs-adoption.md)
- W3 実装と検証: [08-early-stop.md](08-early-stop.md)
- W2 の確定根拠: [../phase02-quality/06-quality-gate.md](../phase02-quality/06-quality-gate.md)
- W4.1 evidence: `../phase04-speed/evidence/w41-validation-20261222.json`,
  `../phase04-speed/evidence/w41-texts-20261222.md`,
  `../phase04-speed/evidence/w41-summary-20261222.md`.
