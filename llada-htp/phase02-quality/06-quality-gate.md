# W2 quality gate and final configuration choice

- 発行: 2026-12-20 (DSH)
- 実施: DSH
- 判定: Vibe (未判定) / DSH 推薦: GO
- ブランチ: `codex/llada-w0-arch`
- W2 基準 HEAD: `3aaea5066` (W1.1 follow-up)
- 作業ツリー: `D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0`
- 端末: NX741J (`PQ85A01-UN`, Android 16, arm64-v8a), `192.168.55.12:5555`
- W2 の変更範囲: `llada-htp/` 配下のみ。llama.cpp 本体コードは変更していない。W1 の `run-probe-device.sh` に `MODEL_PATH` と `CTX` の環境変数追加だけを行った。

## 0. 結論

- Q6_K を BF16 から 2 回量子化し、6,253,805,056 B、SHA256 `1bd3712adba143c89a334834b4b8e38b9eebfa11a5618f346dc6dad55b85d98c` の同一ファイルを得た。290 tensor は Q6_K=225, F32=65。
- Q6_K を HTP に置いた math32 凍結条件の確認は `offloaded 33/33 layers`, `splits = 1`, HTP0 のみ。token hash は BF16/Q4_0 host の math32 参照と同一の `8a24eb62...` だった。
- 8 prompt, 64-token の HTP 行列 48 run と Q6_K CPU arm 8 run, host BF16 reference 8 run を取得した。64-token は **Q6_K steps/block 32 と Q4_0 steps/block 32 の 2 構成だけ**が DSH 目視 8/8 natural かつ機械検出 0 だった。
- その 2 構成を 128-token, 8 prompt で再評価した。**Q6_K steps/block 32 は 8/8 natural** だったが、**Q4_0 steps/block 32 は 6/8 しか natural でなく**、`long_q4_s32_math` は無関係な tree 問題へ完全に逸脱、`long_q4_s32_math2` は設問を読み違えた。Q4_0 は脱落。
- 以上より DSH は **`Q6_K`, `steps/block 32`, `max new tokens 128`, `ub160`, `c192`, `ngl33` を最終選択**とする。64-token の評価では `ub96`, `c128`。Q4_0 は W1 の速度確認用の仮 quant で、最終品質構成には採用しない。
- 128-token の Q6_K s32 実測は mean internal 30,248.68 ms / mean wall 41,868.75 ms (median 30,465.95 / 41,100 ms)。64-token は mean internal 13,504.32 ms / mean wall 23,668.75 ms (median 13,545.50 / 24,035 ms)。Q4_0 s32 は速いが 128-token 品質で失敗する。
- 未実装の終端処理は [05-termination-spec.md](05-termination-spec.md) に設計だけ記述した。W3 の実装対象はこの仕様の first block-boundary early stop とする。

## 1. ゲート・画面・メモリ・記録

### 1.1 serial と gate

- `NPU_ADB=D:/android-sdk/platform-tools/adb.exe`
- `NPU_ADB_SERIAL=192.168.55.12:5555`
- 全端末操作は `bash /d/npu-gate/gate.sh with --project llada [--min-mem <8|9>] -- <script>` で包んだ。Q4_0 は 8 GiB, Q6_K は 9 GiB を指定した。
- 各 W2 スクリプトは gate 取得後 1 秒で `gate status` を取り、`lock: HELD project=llada` を grep で assert した。各 gate の中で `adb start-server` を実行した。gate の `--timeout` は使っていない。
- 共有 gate の待ちは `tq1_0` / `c89` 等の利用中に複数回発生したが、すべて待って取得した。GATE_LOST 74 と GATE_TIMEOUT 75 は発生していない。
- 有効な Q6_K 行列の gate status (抜粋, `evidence/gate/w2-gate-q6-matrix.log`):

```text
== NPU gate status 2026-12-20 03:24:14 ==
lock:   HELD project=llada pid=813 since=2026-12-20 03:24:03 age=1s src=heartbeat
token:  llada pid=813 at=2026-12-20 03:24:04
mem:    MemAvailable=10 GB (10659864 kB)
```

- 有効な Q4_0 行列の gate status (抜粋, `evidence/gate/w2-gate-q4-matrix.log`):

```text
== NPU gate status 2026-12-20 05:06:46 ==
lock:   HELD project=llada pid=93 since=2026-12-20 05:06:42 age=1s src=heartbeat
token:  llada pid=93 at=2026-12-20 05:06:42
mem:    MemAvailable=9 GB (9675312 kB)
```

- 終了後 status (`evidence/gate/w2-gate-status-after.log`):

```text
== NPU gate status 2026-12-20 05:27:46 ==
lock:   free
token:  (none)
mem:    MemAvailable=9 GB (10364856 kB)
```

### 1.2 画面と再現性

- W2 の設定前の値を gate 内で読み、`screen_off_timeout=30000`, `stay_on_while_plugged_in=0` を `/data/local/tmp/llada/w2_screen_original.txt` に記録した。
- `input keyevent KEYCODE_WAKEUP`, `wm dismiss-keyguard`, `svc power stayon true`, `screen_off_timeout=14400000` (4 h) にして Awake を維持した。最後に記録した元値へ戻し、`mWakefulness=Dozing`, timeout=30000, stay_on=0 を確認した。記録: `evidence/gate/w2-gate-wake.log`, `evidence/gate/w2-gate-restore-screen.log`。
- **違反と再実施**: 最初の Q6_K HTP check, Q6_K HTP 64 行列 24 run, Q6_K CPU arm は、W1 終了時の timeout 30000/stay-on 0 が残ったまま画面が Dozing の状態で走らせてしまった。したがって、3:22 の wake より前の Q6_K の端末計測はすべて **無効**として破棄し、Awake 設定後に全 24+check を再実施した。無効データは `evidence/invalid-dozing/` に残した。Awake 後の有効 Q6_K 行列は 3:24 から 3:35、Q6_K CPU arm は 3:38 から 4:03 (math の最初の 2 回は後述の swap で無効) に実施した。
- 最初の Dozing 状態の Q6_K CPU math は `timeout 1800s` で 124 になり、30 分で完了しなかった。Awake 後は 8 prompt が約 25 分で完了した。この原因は画面停止時の CPU 周波数低下として扱い、当該結果は採用しない。
- **swap guard**: 採用する全 run の `peak_swap_kb` は最大 54,656 KiB (53.4 MiB) で、1 GiB を超えるものは 0。非ゼロは `q6_s16_chat` 54,656, `long_q6_s32_code2` 54,400, `q4_s8_code` 30,848 KiB の 3 run だけだった。1 GiB 超の run は無効として再実行した (`evidence/invalid-q6-cpu-math-swap1`, `...swap2`)。
- `am kill-all` は gate 内で前面フォーカスと音声再生状態を確認して実行した。W2 でもフォアグラウンド/再生中のアプリを明示的に kill していない。

### 1.3 記録

- 有効 gate log は `evidence/gate/w2-gate-*.log`。結果は `evidence/results/` (219 files = 64-token HTP 48 run x json/log/metrics + CPU 8 + 128-token 16 + q6 math32 check)、`evidence/logs/` に評価 JSON/表、`evidence/host-bf16/` に host 参照。

## 2. タスク N: Q6_K の変換, 配置, HTP 乗車

### 2.1 変換

```powershell
D:\llada-w0\build-w0\bin\llama-quantize.exe `
  D:\llada-w0\out\iLLaDA-8B-Instruct-BF16-run1.gguf `
  D:\llada-w0\out\q6_K\iLLaDA-8B-Instruct-Q6_K-run1.gguf Q6_K 16
```

同じ入力を run2 にも変換した。

| 項目 | run1 | run2 |
| --- | ---: | ---: |
| bytes | 6,253,805,056 | 6,253,805,056 |
| SHA256 | `1bd3712adba143c89a334834b4b8e38b9eebfa11a5618f346dc6dad55b85d98c` | 同一 |
| tensor 数 | 290 | 290 |
| tensor 型 | F32=65, Q6_K=225 | 同 |
| metadata keys | 40 | 40 |

- quantize log: 5958.12 MiB, 6.5634 BPW; run1 196,221.70 ms, run2 191,859.24 ms。
- metadata の `eos_token_id=2`, `seperator_token_id=6`, `mask_token_id=5`, `bos_token_id=0`, `padding_token_id=1` は W0/W1 と同じ。
- 記録: `evidence/logs/w2-quantize-q6k-run1.log`, `...run2.log`, `evidence/logs/w2-q6-hashes.json`, `evidence/logs/w2-q6-archfacts.json`, `...md`。

### 2.2 device 配置と HTP 乗車

- W2 manifest は `evidence/logs/w2-q6-manifest.json`。prompt 8 files + runner + Q6_K の 10 entry を push し、device SHA を manifest と照合して PASS を確認した。
- device path: `/data/local/tmp/llada/models/iLLaDA-8B-Instruct-Q6_K.gguf`。push 後の free は 2,658,108 KiB (約 2.54 GiB)。Q6_K を消した直後は 8,996,660 KiB。
- W1 runner は model と context を環境変数で受けるよう `MODEL_PATH`, `CTX` を追加した。Q4_0 のときは `CTX=128` 既定のまま、Q6_K 128-token では `CTX=192`, `UB=160` を渡した。runner の更新は W2 の一環。
- HTP 乗車確認 (Awake 後, `q6_math32_check`): `-ngl 33`, `-ub 64`, `-c 128`, `--diffusion-steps 16`, math prompt, `GGML_SCHED_DEBUG=2 -v`。結果:
  - `load_tensors: offloaded 33/33 layers to GPU`
  - `sched_reserve: graph: nodes = 937, splits = 1, input objects = 4, input tensors = 7`
  - SPLIT は HTP0 の 1 個だけ。Debug log の node 割り当ては HTP0 10896 行, CPU 0 行で、CPU fallback は 0。
  - internal total 1,745.45 ms, forward callback 9, wall 9,210 ms, `peak_swap_kb=0`。
  - token hash `8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6` は host Q6_K math32 の結果と一致し、W0.1 BF16 host math32 と W1 Q4_0 host math32 の同 hash とも一致した。
- host Q6_K math32 の確認条件: `-ngl0 -t16 -c128 -b64 -ub64 --diffusion-block-length 32 --diffusion-steps16 --diffusion-algorithm4 --temp0 --top-k0 --top-p1.0 --seed1234 --diffusion-greedy`。結果: `evidence/logs/w2-q6-host-math32.json`, `.log`。
- HTP 乗車データ: `evidence/results/q6_math32_check.json`, `.log`, `.metrics.txt`。

## 3. タスク O: 8 prompt と 64-token HTP 品質行列

### 3.1 prompt set

`prompts/quality-prompts.json`。W0 の math/code/chat の 3 prompt は不変のまま残し、新たに 5 prompt を追加した。全 prompt は iLLaDA HF tokenizer (`trust_remote_code=True`) の chat template (`add_generation_prompt=True`) を通し、n_input=32 を assert した。

| id | category | n_input | token sha256 (full) |
| --- | --- | ---: | --- |
| math | arithmetic | 32 | dffad4f3bc9f0ae70fa1b77d76ecb70755f9669eb0994dd6f71eb9a3ca9fd470 |
| code | code | 32 | ad186e73924e15a3cc77afedecbd36a7b8eb39116042eacada65aab19102cee3 |
| chat | dialogue | 32 | 322ff7d478ac2246505302a77dfb131c2656db621ec5705c3aea40f5a47bd007 |
| math2 | arithmetic | 32 | 317a08a466af5abe96cc01bbcef9cece9431302c5a839163c07f5de88a552c60 |
| explain1 | explanation | 32 | 72bbf6476991586b845308d3dedb361de1cf1efb010171a6852323585ef2d130 |
| dialogue2 | dialogue | 32 | e3c3dc4d6860538bf44d5e0c268e6e8219c2ba8ff9b00a6d4f866ca39cdd28fc |
| code2 | code | 32 | a0748c0eea9edc03e2d2ece2cc889a84e91ef1eefe722d135127e36e11baabb3 |
| knowledge1 | knowledge | 32 | 0be85df2c6e5e681584af3c2a636f81896456edbc4fdfd39a973a0ba9c0fa03e |

- category 内訳: arithmetic 2, code 2, dialogue 2, explanation 1, knowledge 1。
- `quality-prompts.json` には `content`, `messages`, `rendered_prompt`, `prompt_token_ids`, `n_input`, `token_ids_sha256` を保存した。device prompt は `D:\llada-w0\device\w2-prompts\{id}.txt` から push し、device SHA 一致を確認。

### 3.2 64-token 行列 (HTP)

条件: `-ngl 33 -t 16 -c 128 -b 96 -ub 96 --diffusion-block-length 32 --diffusion-steps {24,48,96} --diffusion-algorithm 4 --temp 0 --top-k 0 --top-p 1.0 --seed 1234 --diffusion-greedy`。`--diffusion-steps 24/48/96` は `steps/block 8/16/32` (`steps / (ub/block)`) に対応する。prompt 32 + 64 new tokens = max_length 96。forward callback 数は steps/block 8 で17、16 で33、32 で65 だった。

- 全 48 run の一覧 (hash は generated token sha256 の先頭 16、`alpha_rep` = alphabetic な連続反復 block 数, `same_run` = 同一 token 連続数, `join` = word join 検出数) は **[evidence/w2-quality-table.md](evidence/w2-quality-table.md)**。完全な 64 桁 hash, 全 text, 全 metrics は [evidence/w2-quality-summary.json](evidence/w2-quality-summary.json) にある。
- 目視 3 段階の定義: `natural` = 64 token の切り取りを含め英語として自然に読める; `damaged` = 意味は通るが語が崩れる (語片・脱落・非文法的な破損); `collapsed` = 反復・破綻。64 token 上限による途中終了だけでは減点しない。128 output では first EOS までを回答として評価し、EOS 後の次 turn 生成は終端問題として別記する。
- 機械検出は `scripts/evaluate_quality.py` に固定した threshold:
  - `repeated_block_count=3`: period 1..8 の連続反復 block のうち alphabetic char を含むものを数え、max copies >=3 で `repeated_block`。
  - `same_token_run=5`: 同一 token の連続 >=5 で `same_token_run`。
  - `word_join_overlap_chars=1`: leading space のない subword 継続で、前 token の suffix と次 token の prefix が 1 文字以上一致すれば `word_join`。
  - `max_same_token_run`, `max_repeated_block_count` (数字だけの block も含む), `max_repeated_alpha_block_count`, `repeated_3gram_positions`, `word_join_count` を全 run に記録。machine verdict は `collapsed` (repeated_block または same_token_run), `damaged` (word_join のみ), それ以外 `natural`。
- まず numeric token `222` の 3 連を period1 copies=3 と誤検出した (128 math2)。numeric-only block は collapse 判定から除外するようスクリプトを直し、全 run を再評価した。最終 script の threshold は上記のとおり。

集計 (manual, machine, 8 prompt 単位):

| model | steps/block | natural | damaged | collapsed | machine natural | machine flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_0 | 8 | 1 | 5 | 2 | 5 | 3 |
| Q4_0 | 16 | 3 | 4 | 1 | 7 | 1 |
| Q4_0 | 32 | 8 | 0 | 0 | 8 | 0 |
| Q6_K | 8 | 1 | 5 | 2 | 7 | 1 |
| Q6_K | 16 | 6 | 1 | 1 | 7 | 1 |
| Q6_K | 32 | 8 | 0 | 0 | 8 | 0 |

- 64-token で 8/8 natural かつ machine flag 0 は **Q6_K s32 と Q4_0 s32 だけ**だった。この 2 構成を候補として 128-token に進めた。
- 代表的な失敗 (目視): Q6_K s8 dialogue2 は `...com...` の反復、Q6_K s8 explain1 は `the it it` / `shorter shorter` の反復。Q6_K s16 dialogue2 は `the, wait, no, the, wait, no,...` の周期6 block。Q4_0 s16 math / s8 math は `the` の反復。Q6_K s16 chat は `conc` の語片、Q4_0 s16 code2 は `theing slic` の語破損。すべて `evidence/w2-quality-table.md` の text に検証可能。
- Q6_K s16 は natural 6/8 だが chat が damaged, dialogue2 が collapsed のため 64-token で脱落。Q4_0 s16 は3/8 natural で多くの語破損があり、Q6_K s8 は1/8 natural。s8 / s16 を救う追加の救済策は W2 では実施していない。

### 3.3 Q6_K CPU arm (steps/block 8, 8 prompt)

- Q6_K を `-ngl 0`, `-t16`, `-c128`, `-b96 -ub96`, `steps24` (=8/block) で 8 prompt。HTP と同じ prompt set。
- gate は `--min-mem 9`。Q6_K CPU math の最初の2回は `peak_swap_kb` が 1,944,192 KiB, 3,539,588 KiB で 1 GiB 超だった。1回目は `am kill-all` 後、2回目は前回の CPU prompt 後。3回目 (8 prompt を一巡した後) は `peak_swap_kb=0` になったので採用した。ほか 7 prompt は最初から swap 0。
- 有効 8 run の manual: natural 3, damaged 4, collapsed 1。例: code は `parameters,,,,,,` の破綻、chat は `concise` 付近の崩れ、explain1 は `I it` / `LetFirst` の語片。machine は 8/8 natural (この入力に対する regex の限界)。
- Q6_K HTP s8 と CPU s8 の telemetry (合否ではない):
  - final generated token 列の一致: **0/8** (全 prompt で不一致)。step 列と greedy selection も 0/8 一致。
  - 最初に状態が分かれた `step_tokens` index (0=forward 前): math=4, code=3, chat=4, math2=8, explain1=10, dialogue2=6, code2=1, knowledge1=2。つまりそれぞれ forward 4,3,4,8,10,6,1,2 回後に初めて分かれる。prompt ごとの full detail は summary の JSON に含まれる。
  - 品質が両者で同じく低い prompt もあり、W1/W2 の数値差を HTP だけに帰属する証拠には使わない。W2 では telemetry として記録するだけにする。
- 比較の JSON: `evidence/logs/w2-telemetry-q6-s8-htp-vs-cpu.json`。
- この CPU arm は 128-token 候補の判定には使わない。Q4_0 の CPU 対は W1 にあるので W2 では再実施していない。
- 生データ: `evidence/results/q6_cpu_s8_*.{json,log,metrics.txt}`。最初の swap-invalid data は evidence の invalid ディレクトリ。

### 3.4 host BF16 reference (8 prompt, steps/block 32, 64 token)

- host の `D:\llada-w0\build-w0-probe\llada-token-probe.exe` と BF16 run1 を使用。条件は `-ngl 0 -t16 -c128 -b96 -ub96 --diffusion-block-length 32 --diffusion-steps 96 --diffusion-algorithm 4 --temp 0 --top-k 0 --top-p 1.0 --seed 1234 --diffusion-greedy`。
- 各 prompt は約 1,300-1,510 秒。host BF16 reference は 8 prompt すべてを取得した。
- 結果: **8/8 manual natural, machine flag 0**。BF16 は量子化前の参照として 8 prompt の品質基準を満たす。`evidence/host-bf16/` に全 json/log。
- host BF16 reference の実測は mean total 1,386,065.30 ms, mean process wall 1,396.29 s (約 23.27 分), range 1,299.7-1,509.9 s。参照は品質比較用で候補の速度比較には使わない。
- BF16 reference との final 64-token 列一致 (telemetry; 合否とはしない):
  - Q6_K s32: **3/8 exact** (chat, math2, explain1)。不一致 5 prompt の first differing generated index (0-based) は math=33, code=43, dialogue2=51, code2=41, knowledge1=32。一致した 3 prompt を除き、prefix は 32-51 token 一致後に分かれる。
  - Q4_0 s32: **0/8 exact**。first differing index は math=33, code=21, chat=9, math2=9, explain1=28, dialogue2=30, code2=31, knowledge1=44。
  - BF16 と exact 一致しないこと自体は不合格ではない (HTP の数値差)。ただし品質 gate では BF16 参照 8/8 natural に対して Q6_K s32 は 8/8 natural, Q4_0 s32 は 6/8 natural だった。Q6_K の方が参照に近い。
  - 比較の JSON: `evidence/logs/w2-host-bf16-comparison-q6s32.json`, `...q4s32.json`。
- 注: 大きな I/O 競合を避けるため、Q6_K push / Q4_0 push の間は BF16 reference を一時停止し、push 後に再開した。完了前の prompt は採用していない。完了した 8 prompt のみ上記。

## 4. 128-token 評価 (候補 2 構成, 8 prompt ずつ)

条件: 64-token 行列と同じ HTP `-ngl 33 -t16 -c192 -b160 -ub160 --diffusion-block-length 32 --diffusion-steps 160` (= steps/block 32 x 5 blocks), algorithm 4, temp0, top-k0, top-p1.0, seed1234, greedy。prompt 32 + 128 new tokens。128-token の forward callbacks は 129 (内容4 block x 32 + trailing 1)。

| model | prompt | token sha256 (16) | machine | manual |
| --- | --- | --- | --- | --- |
| Q4_0 | math | 9c8bc24e17fcc6c2 | natural | collapsed |
| Q4_0 | code | 428e2ef47c763d0b | natural | natural |
| Q4_0 | chat | 2a66c18a71f3fac0 | natural | natural |
| Q4_0 | math2 | 5dd17fdc6579e082 | natural | damaged |
| Q4_0 | explain1 | 7e713affab3b2048 | natural | natural |
| Q4_0 | dialogue2 | b206b6350c70428a | natural | natural |
| Q4_0 | code2 | 53f1ae7fe134a0cb | natural | natural |
| Q4_0 | knowledge1 | ab2ac46d7f277bdb | natural | natural |
| Q6_K | math | 748e899ee8dea31d | natural | natural |
| Q6_K | code | 7326af45b06706dc | natural | natural |
| Q6_K | chat | 9899f66637ca97da | natural | natural |
| Q6_K | math2 | 5d357cc38e69e39e | natural | natural |
| Q6_K | explain1 | 1b6739bcd94bc848 | natural | natural |
| Q6_K | dialogue2 | 1c61c6eb353a36fd | natural | natural |
| Q6_K | code2 | 46affcf7f1da3a7f | natural | natural |
| Q6_K | knowledge1 | 7cf00e8a0839da36 | natural | natural |

- **Q6_K s32 128: 8/8 natural, machine flag 0。合格。**
- **Q4_0 s32 128: 6/8 natural。math は `tree with n nodes ... divisible by k` という全く別の問題へ逸脱して collapsed。math2 は「37 times something」と設問を読み違え damaged。32-token までは見えなかった長文化の劣化。不採用。**
- 128 token では Q6_K の 3 prompt (chat, knowledge1, math) と Q4_0 knowledge1 で `<[EOS]>` id2 が出現した。EOS 後も固定長生成が続き、`<[BOS]>user...` の次 turn が付いた。この試運転は早期停止未実装の既知の挙動で、W3 の設計 [05-termination-spec.md](05-termination-spec.md) で扱う。目視は first EOS までの回答で判定した。
- `Q4_0 s32 128` の math の evidence: `evidence/results/long_q4_s32_math.json` の text。prompt token は quality-prompts.json の math と一致を確認済み (入力間違いではない)。ほか long results は `evidence/results/long_*`。
- 256-token は W2 の任意項目なので実行していない。

## 5. 時間と応答時間予測

有効 run の実測 (mean, range; wall は model load/HTP init を含む):

| model | tokens | n_forward | internal mean ms | internal range ms | wall mean ms | wall range ms | per-forward mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q6_K | 64 | 65 | 13,504.32 | 13,111.96-13,778.21 | 23,668.75 | 22,480-24,630 | 207.76 |
| Q6_K | 128 | 129 | 30,248.68 | 29,217.36-30,898.27 | 41,868.75 | 40,020-45,270 | 234.49 |
| Q4_0 | 64 | 65 | 8,774.11 | 8,015.09-9,248.27 | 14,330.00 | 12,330-15,360 | 134.99 |
| Q4_0 | 128 | 129 | 21,046.02 | 19,604.01-21,895.47 | 27,402.50 | 25,530-28,750 | 163.15 |

- 中央値は summary の raw data にあり、Q6_K 128 は total 30,465.95 ms / wall 41,100 ms、Q6_K 64 は 13,545.50 / 24,035 ms。
- 実測の forward 数 (prompt 32, block32, ub=96 または160) は、総 block 数 `B=(32+gen)/32` として `F=(B-1)*steps_per_block+1`。64: B=3, step32 ->65、128: B=5, step32 ->129。
- ub 依存を含めた一次補間 (実測 ub96<->160 の mean per-forward):
  - Q6_K s32: `t_f(ub) ≈ 207.76 + (234.49-207.76)*(ub-96)/64` ms。
  - Q4_0 s32: `t_f(ub) ≈ 134.99 + (163.15-134.99)*(ub-96)/64` ms。
  - 例えば `t_internal ≈ F * t_f(ub)`。wall はこれに起動/ロード/初期化の実測差 (Q6_K 64 mean 10.16 s, 128 mean 11.62 s; Q4_0 64 mean 5.56 s, 128 mean 6.36 s) を足す。起動差は run と端末状態で変動するので 10 秒前後は目安。
  - この式は ub96 と ub160 の 2 点の補間で、160 を超える ub への外挿は未検証。Q6_K は Q4_0 より per-forward が 1.5 倍前後遅く、wall では 20 秒前後の差になる。
- 終端早期停止の追加見積りは [05-termination-spec.md](05-termination-spec.md) の §4。Q6_K 128 の 3 prompt は block-boundary stop で forward 数が 129 ->96/96/128、per-step なら 85/73/120 になる。残り5 prompt は EOS が128中に無いので savings はない。

## 6. 最終選択 (Task P)

**DSH final configuration choice:**

```text
model: Q6_K (llama-quantize from BF16 run1, sha256 1bd3712a...)
prompt: quality-prompts.json / tokenizer chat template
block_length: 32
steps/block: 32
max new tokens: 128 (c192 -b160 -ub160)
ngl: 33 (HTP only; offloaded 33/33, splits=1 on math32 check)
algorithm: 4 (confidence based), greedy, temp 0, seed 1234
```

- 64-token だけの短い運用の設定は `c128 -b96 -ub96`, steps96。
- Q4_0 は 64-token s32 では合格するが 128-token で失敗するので、品質ゲート通過構成からは除外する。Q6_K s32 以外に 128-token で全 prompt natural の構成はない (W2 では選択肢を 2 構成に絞って評価した)。
- W2 の結果に基づく DSH の推薦は GO (W3 はこの構成で、まず block-boundary 早期停止の設計を実装して検証する)。最終の GO/NO-GO は Vibe 判定。

## 7. 失敗・逸脱・限界 (必ず残す)

- Dozing のまま Q6_K 初回 HTP check / 64 行列 / CPU arm を実行して無効扱い。すべて Awake 後にやり直した。`evidence/invalid-dozing/` に保存。最初の Q6_K CPU math は 30 分 timeout (124) で中途終了。
- Q6_K CPU math の swap 超過 (1.94 GiB, 3.54 GiB) の 2 回は無効として再実行した。最終 8 prompt は valid。`evidence/invalid-q6-cpu-math-swap1/`, `...swap2/`。
- Q6_K 128 math2 で numeric `222` を repeated-block と誤検出し、threshold 条件を alphabetic block に限定して再評価した。最終判定は natural。
- BF16 reference の最初の起動では probe の DLL path が足りず rc=-1073741515 で即失敗 (結果なし)。PATH を修正して再実行した。途中で host I/O 競合を減らすため BF16 reference を一時停止/再開した (完了 prompt のみ採用)。最初の未完了 math 実行は採用していない。
- Q6_K push の最初の `adb start-server` 後、`adb shell df` が一度だけ daemon connect error を出したが、次の `adb devices` と `adb push` は成功し、manifest SHA 照合も PASS した。計測ではないのでそのまま続行した。`w2-gate-push-q6.log` に記録。
- gate 待ちを解消するため、min-mem9 でメモリ待ち中の gate を一度止めて gated `am kill-all` を実行し、同じ push を再取得して実施した。この間の gate release/reacquire は記録に残した (取り消し可能なアウトプットなし)。`w2-gate-free-memory*.log`。
- 64-token の目視判定は DSH の主観。machine 判定だけでは chat 等の語破損や off-topic を拾えない。逆に機械 flag があっても manual natural の例は今回ない。
- EOS 早期停止は未実装。128-token の EOS 後次 turn は termination 仕様の対象で、品質 natural の判定では first EOS までを使った。
- 256-token は任意なので未実施。Q4_0 CPU arm は W1 参照があるので追加しなかった。device 上の他プロジェクトデータには触れていない。

## 8. 再現用 command と evidence

主要 script (すべて `llada-htp/phase02-quality/scripts/`):

- `build_quality_prompts.py`, `evaluate_quality.py`, `summarize_w2.py`, `run_host_bf16_reference.ps1`
- `30-push-q6.sh`, `31a-q6-htp-check.sh`, `31-run-q6-htp-matrix.sh`, `32-run-q6-cpu8.sh`, `32a-swap-q6-to-q4.sh`, `32b-q6-cpu-math-retry.sh`
- `33-run-q4-htp-matrix.sh`, `34-run-q6-s32-128.sh`, `35-run-q4-s32-128.sh`, `40-w2-wake.sh`, `41-w2-restore-screen.sh`

代表的な gate 呼び出し:

```bash
export MSYS_NO_PATHCONV=1
export NPU_ADB=D:/android-sdk/platform-tools/adb.exe
export NPU_ADB_SERIAL=192.168.55.12:5555
bash -lc 'bash /d/npu-gate/gate.sh with --project llada --min-mem 9 -- bash /d/ghq/github.com/yuubinnkyoku/llama.cpp-w0/llada-htp/phase02-quality/scripts/31-run-q6-htp-matrix.sh'
```

- 全 valid run の hash, text, 機械値, manual, time, swap は `evidence/w2-quality-summary.json`。全 64-token 行列と 128 候補は `evidence/w2-quality-table.md`。
- source script と prompt: `scripts/`, `prompts/quality-prompts.json`。
- gate raw: `evidence/gate/w2-gate-*.log`, final status `evidence/gate/w2-gate-status-after.log`。
- 全 valid raw result: `evidence/results/` (219 files, `q6_math32_check` を含む)、host ref: `evidence/host-bf16/`。
- invalid evidence: `evidence/invalid-dozing/`, `evidence/invalid-q6-cpu-math-swap1/`, `...swap2/`。
- Q6_K facts: `evidence/logs/w2-q6-archfacts.*`, hashes, quant logs, manifest; host comparison output in `evidence/logs/w2-q6-host-math32.*`。
- W2 の master quality gate report: 本ファイル。終端設計: `05-termination-spec.md`。

## Appendix A: 64/128/CPU detail tables (hash, machine values, manual verdict)

## 48-run 64-token HTP grid

| model | spb | prompt | token sha256 (16) | mech | alpha_rep | same_run | join | manual |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| q4 | 8 | math | a209b60679b53896 | collapsed | 10 | 3 | 0 | collapsed |
| q4 | 8 | code | 6ad0dc3985786f57 | natural | 2 | 2 | 0 | damaged |
| q4 | 8 | chat | 4adf8b8fa454d74e | natural | 0 | 2 | 0 | damaged |
| q4 | 8 | math2 | 965977eff1e9d830 | natural | 0 | 1 | 0 | natural |
| q4 | 8 | explain1 | b39bff3d9c7d7fa4 | collapsed | 15 | 1 | 0 | collapsed |
| q4 | 8 | dialogue2 | 19395a277fdabd5c | natural | 2 | 3 | 0 | damaged |
| q4 | 8 | code2 | d3669d266aeb043d | damaged | 0 | 2 | 1 | damaged |
| q4 | 8 | knowledge1 | 97ab92db537899ca | natural | 0 | 1 | 0 | damaged |
| q4 | 16 | math | 654f6afd5f4ed525 | collapsed | 12 | 1 | 0 | collapsed |
| q4 | 16 | code | 49959d00d2603749 | natural | 0 | 1 | 0 | natural |
| q4 | 16 | chat | e73bb9b30daa0eaf | natural | 0 | 1 | 0 | damaged |
| q4 | 16 | math2 | 1bc0d7567c8b92d2 | natural | 0 | 1 | 0 | natural |
| q4 | 16 | explain1 | 1ea7ad4373f5f3ed | natural | 0 | 1 | 0 | natural |
| q4 | 16 | dialogue2 | 0c6e96e72a128352 | natural | 2 | 2 | 0 | damaged |
| q4 | 16 | code2 | c6e5345bcf0303fa | natural | 0 | 1 | 0 | damaged |
| q4 | 16 | knowledge1 | 368bd49fb84144ac | natural | 0 | 1 | 0 | damaged |
| q4 | 32 | math | c66ae844754b265a | natural | 0 | 1 | 0 | natural |
| q4 | 32 | code | d2fefd314e7b361d | natural | 0 | 1 | 0 | natural |
| q4 | 32 | chat | 7f4eabfb0104c803 | natural | 0 | 1 | 0 | natural |
| q4 | 32 | math2 | 1a52149bd9ef6517 | natural | 0 | 1 | 0 | natural |
| q4 | 32 | explain1 | d6d25e427510128f | natural | 0 | 1 | 0 | natural |
| q4 | 32 | dialogue2 | 32bafa43a74b701a | natural | 0 | 1 | 0 | natural |
| q4 | 32 | code2 | 0732123806b8b3ac | natural | 0 | 1 | 0 | natural |
| q4 | 32 | knowledge1 | be2ca8b0fd6fb558 | natural | 0 | 1 | 0 | natural |
| q6 | 8 | math | f94434dae8e7db1c | natural | 0 | 1 | 0 | damaged |
| q6 | 8 | code | 25fad8faf1739b23 | natural | 2 | 2 | 0 | damaged |
| q6 | 8 | chat | ae098163301bd621 | natural | 0 | 1 | 0 | damaged |
| q6 | 8 | math2 | b7e4010176070b29 | natural | 0 | 2 | 0 | natural |
| q6 | 8 | explain1 | 23ca6438a6d177b1 | collapsed | 3 | 3 | 0 | collapsed |
| q6 | 8 | dialogue2 | f2428b73920a8abd | natural | 2 | 2 | 0 | collapsed |
| q6 | 8 | code2 | 05adc7e8d5c8273e | natural | 2 | 2 | 0 | damaged |
| q6 | 8 | knowledge1 | eeee001adacc7cac | natural | 0 | 1 | 0 | damaged |
| q6 | 16 | math | 3171d04f730b588d | natural | 0 | 1 | 0 | natural |
| q6 | 16 | code | 53be4efe5c2941fd | natural | 0 | 1 | 0 | natural |
| q6 | 16 | chat | 96714c5bfedcfb83 | natural | 0 | 1 | 0 | damaged |
| q6 | 16 | math2 | 160ca27ee5a0aa80 | natural | 0 | 2 | 0 | natural |
| q6 | 16 | explain1 | 1786af108528213d | natural | 0 | 1 | 0 | natural |
| q6 | 16 | dialogue2 | ea58070a028f84e5 | collapsed | 5 | 1 | 0 | collapsed |
| q6 | 16 | code2 | 1a9b9a540a643c41 | natural | 0 | 1 | 0 | natural |
| q6 | 16 | knowledge1 | 7bb5dcbf3b1a5de4 | natural | 0 | 1 | 0 | natural |
| q6 | 32 | math | 34ff97064dbc974c | natural | 0 | 1 | 0 | natural |
| q6 | 32 | code | c954bb6c1da21bb3 | natural | 0 | 1 | 0 | natural |
| q6 | 32 | chat | 0796dbce7f93a1ff | natural | 0 | 1 | 0 | natural |
| q6 | 32 | math2 | 160ca27ee5a0aa80 | natural | 0 | 2 | 0 | natural |
| q6 | 32 | explain1 | 979e0ee52f36f1db | natural | 0 | 1 | 0 | natural |
| q6 | 32 | dialogue2 | 1050df3e1fc55696 | natural | 0 | 1 | 0 | natural |
| q6 | 32 | code2 | 15e63fa725d5319c | natural | 0 | 1 | 0 | natural |
| q6 | 32 | knowledge1 | d0e14dac48cf88bb | natural | 0 | 1 | 0 | natural |

## 64-token counts

| model | spb | natural | damaged | collapsed | machine natural | machine flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q4 | 8 | 1 | 5 | 2 | 5 | 3 |
| q4 | 16 | 3 | 4 | 1 | 7 | 1 |
| q4 | 32 | 8 | 0 | 0 | 8 | 0 |
| q6 | 8 | 1 | 5 | 2 | 7 | 1 |
| q6 | 16 | 6 | 1 | 1 | 7 | 1 |
| q6 | 32 | 8 | 0 | 0 | 8 | 0 |

## 128-token selected configurations

| model | prompt | token sha256 (16) | mech | manual |
| --- | --- | --- | --- | --- |
| q4 | math | 9c8bc24e17fcc6c2 | natural | collapsed |
| q4 | code | 428e2ef47c763d0b | natural | natural |
| q4 | chat | 2a66c18a71f3fac0 | natural | natural |
| q4 | math2 | 5dd17fdc6579e082 | natural | damaged |
| q4 | explain1 | 7e713affab3b2048 | natural | natural |
| q4 | dialogue2 | b206b6350c70428a | natural | natural |
| q4 | code2 | 53f1ae7fe134a0cb | natural | natural |
| q4 | knowledge1 | ab2ac46d7f277bdb | natural | natural |
| q6 | math | 748e899ee8dea31d | natural | natural |
| q6 | code | 7326af45b06706dc | natural | natural |
| q6 | chat | 9899f66637ca97da | natural | natural |
| q6 | math2 | 5d357cc38e69e39e | natural | natural |
| q6 | explain1 | 1b6739bcd94bc848 | natural | natural |
| q6 | dialogue2 | 1c61c6eb353a36fd | natural | natural |
| q6 | code2 | 46affcf7f1da3a7f | natural | natural |
| q6 | knowledge1 | 7cf00e8a0839da36 | natural | natural |

## Q6 CPU arm, steps/block 8

| prompt | token sha256 (16) | mech | manual |
| --- | --- | --- | --- |
| math | b0b8da40ef28942a | natural | natural |
| code | 627edf950302b1db | natural | collapsed |
| chat | 6b3239b4521466a4 | natural | damaged |
| math2 | 83b6247f76716c7a | natural | natural |
| explain1 | e41bc5141ad5f734 | natural | damaged |
| dialogue2 | e1358e906c357570 | natural | damaged |
| code2 | d6f12463a02d856b | natural | damaged |
| knowledge1 | 937f5e0d70d8ede5 | natural | natural |
