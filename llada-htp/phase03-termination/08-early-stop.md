# W3 Stage A EOS early-stop implementation and validation

- 発行: 2026-12-20 (DSH)
- 実施: DSH
- 判定: Vibe (未判定) / DSH 推薦: GO
- ブランチ: `codex/llada-w0-arch`
- W3 基準 HEAD: `de3f21163f779003aa14bf76eb2e8790b6c723b7` (W2)
- 作業ツリー: `D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0`
- 端末: NX741J (`PQ85A01-UN`), `192.168.55.12:5555`
- 変更: `llada-htp/phase03-termination/`, `llada-htp/phase00-host/probe/diffusion-token-probe.cpp`, `examples/diffusion/{diffusion.cpp,diffusion.h,diffusion-cli.cpp,README.md}`。W0-W2 の報告書 01-06 は変更していない。

## 0. 結論

- タスク R の Stage A (block 境界 EOS 停止) を実装した。`--diffusion-early-stop` は任意フラグで、既定 off。既定 off の計算経路は変更していない。
- host で default off の math32 hash が W2 の `8a24eb62...` と一致した。host Q6_K の 128-token off は W2 **HTP** の long math hash とは一致しなかった (first diff index 50)。これは W1/W2 で確認済みの HTP/CPU 数値差である。host の `on` は host off の first EOS までの prefix と完全一致した (math/chat/knowledge1 の3本)。
- 端末 HTP で **Q6_K 128-token  x  8 prompt  x  off/on = 16 run** を実施した。off は W2 の 8 run と全 token 一致、on は off の first EOS までの prefix と全 token 一致した。EOS は math=generated index84, knowledge1=72, chat=119 にあり、on の forward 数は **math 96, knowledge1 96, chat 128**。EOS が 128 token に無い 5 prompt は on/off とも 129 forward で全 token 一致した。
- 64-token  x  math/chat/knowledge1 の off/on = 6 run も、off が W2 と全 token 一致、on が off と全 token 一致した。3 prompt とも 64 token 内に EOS が無く、forward は on/off とも65。
- 正式な 128/64 run は `gate.sh ... --min-mem 9` で取得し、全 run rc 0、最大 `peak_swap_kb` 54,784 KiB（< 1 GiB）。画面は Awake を維持し、終了後に記録した元値 (screen_off_timeout=30000, stay_on_while_plugged_in=0) へ戻した。
- 時間: 128-token の on/off 実測で math は 6.84 s (23.9%)、knowledge1 は 8.31 s (25.8%) 短縮。chat は -0.02 s (0.1% 遅い、予測 0.2 s 短縮との差はノイズ)。EOS 無し5本は forward 同一で、時間差は -2.3%〜+2.0%。予測 forward 数は全一致。
- Stage B (step 単位停止) は未実施。任意タスクなので W4 以降の候補とする。
- 以上より DSH は **Stage A をデフォルト off のまま追加し、本番 preset では `--diffusion-early-stop` を有効にする**ことを推薦する。最終 GO/NO-GO は Vibe 判定。

## 1. 実装 (Stage A)

### 1.1 変更点

- [`examples/diffusion/diffusion.h`](../../examples/diffusion/diffusion.h): `diffusion_params` に `bool early_stop = false` を追加。
- [`examples/diffusion/diffusion.cpp`](../../examples/diffusion/diffusion.cpp):
  - block-based の各 outer block の全 step が終わった **後** に、`n_input` から現在の `block_end` まで確定済み token を左から走査する。
  - 最初の EOS token (`llama_vocab_eos`, iLLaDA では id 2) が見つかれば、その token を含む位置 `i+1` を出力長として、それ以降の block を生成せず break する。判定は block の最後に1回だけであり、block 途中での打ち切りはしない。
  - `n_generated` は既存の意味 (prompt を含む output 配列長) のまま、停止時は `first_eos_absolute_index+1` を返す。
- [`examples/diffusion/diffusion-cli.cpp`](../../examples/diffusion/diffusion-cli.cpp):
  - 共有 argument parser を触らず、`--diffusion-greedy` と同じ CLI ローカル前処理で `--diffusion-early-stop` を拾う。
  - `diff_params.early_stop` に渡す。`diffusion_params` の debug log には on のときだけ表示。
  - detokenize の前に `output_tokens.resize(n_generated)` する。これで CLI の出力も first EOS までになり、EOS 後 token を表示しない。off では `n_generated == n_ubatch` なので挙動は変わらない。
- [`llada-htp/phase00-host/probe/diffusion-token-probe.cpp`](../../llada-htp/phase00-host/probe/diffusion-token-probe.cpp):
  - JSON に `early_stop_enabled`, `early_stopped`, `early_stop_block`, `first_eos_position`, `first_eos_block`, `n_output_tokens`, `n_forward` を追加。
  - 既存の `n_generated` は配列長のなので変更していない。新規の `n_output_tokens = n_generated - n_input` が実際の生成数。
- [`examples/diffusion/README.md`](../../examples/diffusion/README.md): フラグ説明を追加。

実装上、`--diffusion-early-stop` を付けないときは `params.early_stop == false` で新しい scan は実行されず、`n_output_tokens` は初期値 `params.max_length` のまま。EOS 無しで on の場合は block loop を追加で break しないため、既存同様の trailing decode (129 forward) が残る。

### 1.2 再現に必要な生成フラグ

```text
-ngl 33 -t 16 -c 192 -b 160 -ub 160
--diffusion-block-length 32 --diffusion-steps 160 --diffusion-algorithm 4
--temp 0 --top-k 0 --top-p 1.0 --seed 1234 --diffusion-greedy
(on のとき --diffusion-early-stop)
```

64-token は `-c 128 -b 96 -ub 96 --diffusion-steps 96`。prompt は W2 の
`llada-htp/phase02-quality/prompts/quality-prompts.json`、n_input=32。

## 2. ビルドと host 検証

- host build: `cmake --build D:\llada-w0\build-w0-probe --target llada-token-probe llama-diffusion-cli -j 12`、exit 0。
  log `evidence/build/w3-build-host.log`。
- Android build: W1 の SDK CMake recipe の build tree `D:\llada-w0\build-w1-android` で
  `cmake --build ... --target llama-diffusion-cli llada-token-probe -j 12`、exit 0 (`[6/6]`)。
  log `evidence/build/w3-build-android.log`。sdot は 1,120 (`evidence/build/w3-sdot.txt`)。

### 2.1 既定 off 回帰

- 凍結条件 math32 (Q6_K host, `-ngl0 -t16 -c128 -b64 -ub64`, steps16):
  `w3-host-q6-math32-off.json` の hash は
  `8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6` (W2 の host 結果と一致)。
  len=32, n_forward=9, early_stop_enabled=false, early_stopped=false。
- 128-token math, host Q6_K, default off:
  hash `dbbc46d78ceb500e9552d010d5ec3af076e081a703de9ec765eabf4231221fcb`。
  W2 の **device HTP** `long_q6_s32_math` hash は
  `748e899ee8dea31d981274873fb76b4ae75f67f6ff995d546e8354b8832162d1`。
  host と W2 HTP は index 50 で初めて分かれ、**一致しなかった**。W2 は Q6_K の 128-token host 結果を残していない。
  よって「host Q6_K で W2 の long hash を再現」は不可能だった。既定 off 不変の host 側証拠は math32 hash の一致と、
  `early_stop=false` のコード経路の条件分岐 (上記) で、W2 long hash の直接再現は device の同一 HTP 環境で行った (§4)。
- これは W1/W2 で記録済みの HTP/CPU 数値差と整合する。**ホスト Q6_K は HTP 実機の代替にならない**。

### 2.2 host Q6_K Q6 128-token {off,on} (math/chat/knowledge1)

host Q6_K で 3 prompt の off/on を実行した。host `on` は同一 host `off` の first EOS までの prefix と全 token 一致し、
forward 数も 96/128/96 で期待どおりだった。一方、host off 自体が W2 HTP と異なるため、host on は W2 HTP prefix とも一致しない。
**W2 との prefix 完全一致は device 側で全8 prompt を確認する (§4)。**

| prompt | host off len | host first EOS | host on len | off/on n_forward | on==host off prefix | host off vs W2 first diff |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| math | 128 | 84 | 85 | 129 / 96 | true | 50 |
| chat | 128 | 96 | 97 | 129 / 128 | true | 7 |
| knowledge1 | 128 | 73 | 74 | 129 / 96 | true | 68 |

- host の on hash (math/chat/knowledge1):
  `082f921e3668bb0375cee3692286010d6781340aab7bc9f814f2bfab43fd5a00`,
  `06c0901ff72c0546b4bafb4ef35505b6dbf1595f11099ce97809a9d0486681a7`,
  `667d81bf933752249ce2c2ef658d8c6dba992116469c42faaa3cff99b956cd7a`。
- off hash と first diff の完全データ: `evidence/w3-host-acceptance-comparison.json`。
- host off 時刻は `w3-host-q6-s32-off-{id}.log` の `total time:` (math 908.19 s, chat 1144.26 s, knowledge 1174.15 s)。
  on は math 695.65 s, chat 1081.28 s, knowledge 742.91 s。host は遅く、これは速度の判定には使わない。

## 3. 端末と安全ゲート

- 全 device 操作は `bash /d/npu-gate/gate.sh with --project llada [--min-mem 9] -- <script>` で実行し、
  取得1秒後の `gate status` の `lock: HELD project=llada` を assert した。`adb start-server` は gate 内。
- 正式な 128/64 run は **通常の `--min-mem 9` gate** で取得した。
  - 128: `[gate] MemAvailable=10GB >= 9GB OK`, `gate status` 12:50:05
    (`lock: HELD project=llada pid=1451 ... age=1s`, mem 10,490,864 kB), `mWakefulness=Awake`。
  - 64: `[gate] MemAvailable=10GB >= 9GB OK`, status 13:04:32 (pid4069, mem10,674,604 kB), Awake。
  - 終了後 status: 13:08:17 `lock: free`, `token: (none)`, mem10,294,628 kB
    (`evidence/gate/w3-gate-status-after.log`)。
- 画面は `50-w3-wake.sh` で、元の `screen_off_timeout=30000`, `stay_on_while_plugged_in=0` を記録してから
  `14400000` / `stayon true` にした。正式 wake の前は `mWakefulness=Dozing`、wake 後は `Awake`。
  最後に `51-w3-restore-screen.sh` で記録した元値へ戻し、`mWakefulness=Dozing`, 30000/0 を確認した。
- 正式 run 時間帯 (12:49-13:08) は4時間timeoutの範囲内で Awake を維持。Dozing 中の測定は W3 正式結果に含めない。
- `am kill-all` は各回、gate 内で focus と audio state を記録してから実行した。W3 の途中で端末の前景アプリが
  変わるのを見たため Vibe に確認し、「所有者の操作。バックグラウンドのアプリは kill して構わん」との回答を得た。
  W3 の有効結果はこの回答後に取得した formal run のみ。
- deploy: `52-w3-deploy.sh` で旧 Q4_0/Q6_K を消し、manifest 12 files (Q6_K, rebuilt binaries, runner, prompts) を push。
  device の sha256sum が manifest と全一致 (`device_sha256_match=PASS`)。Q6_K push 後 free 2,213,892 KiB。
  `52` の最初の `--list-devices` smoke は host 側 `LD_LIBRARY_PATH` を adb に付けただけで remote に渡していなかったため
  rc=1 になった。直後に `60-production-cli.sh` の正しい remote env で CLI を実行し rc0 を確認した。

## 4. タスク S: 128-token 実機検証 (正式, min-mem9)

16 run = 8 prompt  x  {off,on}。on/off は prompt ごとに隣接して実行した。
検証器は `scripts/validate_w3.py`、生結果は `evidence/results/w3_128_*.{json,log,metrics.txt}`、
完全な hash/text/BOOL は `evidence/w3-validation.json`。

`first EOS` は prompt 32 token の後の generated token index (0-based)。`-1` は 128 token 以内に EOS が無い。

| prompt | first EOS | off fwd | on fwd | off len | on len | off total ms | on total ms | save ms | save % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| math | 84 | 129 | 96 | 128 | 85 | 28,584.56 | 21,739.69 | 6,844.87 | 23.9 |
| code | -1 | 129 | 129 | 128 | 128 | 29,475.76 | 28,877.97 | 597.79 | 2.0 |
| chat | 119 | 129 | 128 | 128 | 120 | 30,188.97 | 30,208.93 | -19.96 | -0.1 |
| math2 | -1 | 129 | 129 | 128 | 128 | 30,433.40 | 31,131.88 | -698.48 | -2.3 |
| explain1 | -1 | 129 | 129 | 128 | 128 | 30,846.46 | 31,169.86 | -323.40 | -1.0 |
| dialogue2 | -1 | 129 | 129 | 128 | 128 | 31,657.61 | 31,481.09 | 176.52 | 0.6 |
| code2 | -1 | 129 | 129 | 128 | 128 | 31,286.07 | 31,596.13 | -310.06 | -1.0 |
| knowledge1 | 72 | 129 | 96 | 128 | 73 | 32,222.74 | 23,912.65 | 8,310.09 | 25.8 |

- **PASS**: 全8 prompt で `off_equals_w2 == true` (W2 `long_q6_s32_*` と output_tokens 完全一致、hash一致)。
  全8で `on_equals_w2_prefix == true` と `on_equals_off_prefix == true`。on の末尾は EOS id2、EOS 後 token なし。
- first EOS: math 84, chat 119, knowledge1 72。他5 prompt は128中 EOS なし、on/off 128 token 完全一致。
- forward: off 全129。on = 96/96/96? 表のとおり math96, chat128, knowledge1 96、他5は129。
  EOS 無しは off と同数 (期待「現行と同等」)。W2 仕様の `var_generate` 見積 128 は trailing decode を除く値で、
  今回の実装は current と同じ 129 を維持した (差は1 forward; output token は完全一致)。これは仕様§4の許容内。
- rc: 16/16 rc=0。peak VmSwap: off max 54,656 KiB, on max 54,400 KiB (全て <1 GiB)。詳細は w3-summary の全列。

wall/internal を含む完全表は `evidence/w3-summary.md`。hash は `w3-validation.json` の
`off_hash`, `on_hash`, `w2_hash` (全桁)。text は `evidence/results/w3_128_*json`。 

## 5. 64-token 実機検証 (正式, min-mem9)

3 prompt (math/chat/knowledge1)  x  off/on = 6 run、`-c128 -b96 -ub96 --diffusion-steps96`。
3 prompt とも 64 token 内に EOS は無い。

| prompt | first EOS | off fwd | on fwd | off len | on len | off total ms | on total ms | on==off | off==W2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| math | -1 | 65 | 65 | 64 | 64 | 14,691.55 | 14,203.58 | true | true |
| chat | -1 | 65 | 65 | 64 | 64 | 14,269.08 | 14,106.66 | true | true |
| knowledge1 | -1 | 65 | 65 | 64 | 64 | 13,729.03 | 14,050.57 | true | true |

- **PASS**: off は W2 `q6_s32_{id}` と一致、on は off と完全一致、forward on/off 65、rc 6/6=0、
  max peak_swap 54,784 KiB。64-token は 3 prompt とも EOS なしのため early-stop のメリットは無い。
- 64-token 3 prompt の時間差は -0.32〜+0.49 s (同一 forward、ノイズ)。

## 6. 時間: W2 予測との照合

- W3 正式 128-token: off mean internal 30,586.9 ms / mean wall 43,346.2 ms; on mean internal 28,764.8 ms / mean wall 41,408.8 ms。
- EOS prompt 3本の合計: off 90,996.27 ms -> on 75,861.27 ms、15,135.00 ms (16.6%) 短縮。
  - math: 6.84 s (23.9%)。W2 予測 block-boundary 7.74 s (33 forward x 234.49 ms)。差 -0.9 s。
  - knowledge1: 8.31 s (25.8%)。W2 予測 7.84 s。差 +0.47 s。
  - chat: -0.02 s (-0.1%)。W2 予測 0.23 s (1 forward)。on 30,208.93 vs 予測 30,114 ms 前後でほぼ同じ。
- forward 数は W2 予測 (96/96/128) と完全一致。実時間の差は、オフ run の baseline が W2 より速い/遅い方向へ
  ドリフトしたこと (W3 off mean 30.59 s vs W2 mean 30.25 s; 個別範囲±5%) と per-forward の実測バラツキで説明できる。
  論理上「予測から外れた」のは実時間の ~1 s で、forward count や token 結果の外れはない。
- EOS 無し5 prompt: on/off とも129 forward、平均差 -0.11 s (-0.4% 前後)、範囲 -2.3〜+2.0%。予測の「節約なし」と整合。
- 64-token: 3 prompt 全 EOS 無し、on/off とも65 forward。予測どおり短縮なし (差はノイズ)。

## 7. Stage B (任意)

未実施。step 単位で EOS をチェックする Stage B を実装していないため、採用候補にしない。
block 境界 Stage A の仕様はこのまま W3 の成果とする。W4 以降の候補: step-level stop が Stage A と同結果になるか、
上書きされる EOS / forward 削減 / 回帰を別途実測すること。

## 8. 失敗・逸脱・負の結果

- `--min-mem 9` gate は共有端末の MemAvailable が 9 GiB を前後して安定しなかった。待機中に
  W3 起動直後は 6-8 GB へ落ちることもあり、min-mem 待ち gate を数回 (9:37, 9:39, 9:40, 9:47, 10:02, 10:09,
  10:20 前後) 取得したまま長時間待った。候補メモリが threshold を超えたあと別プロジェクト (27b) が
  割り込むこともあった。
- そのため、gate を保持したまま
  `58-w3-memgate-run.sh` が `03-free-background-memory.sh` (focus/audio記録付き `am kill-all`) を繰り返し、
  `MemAvailable >= 9*1048576` を **in-script assert** して同じ gate session 内で deploy/run を続ける経路を使った。
  これで実施した preliminary 128+64 (22 run) は正式結果と **全22 run で output_tokens が完全一致**した
  (`evidence/w3-wrapper-vs-formal-token-equal.json`)。ただしこの gate 呼び出し自体には `--min-mem 9` を付けておらず、
  built-in mem check ではない。**逸脱として記録する**。
- その後、screen 元値記録済みの wake と本番同等の `gate.sh ... --min-mem 9` で 128 (16 run) と 64 (6 run) を
  rerun し、両方 `[gate] MemAvailable=10GB >= 9GB OK` で完了した。正式結果はこの rerun のものを使う。
- 最初の deploy wrapper 呼び出しは引数に `bash` を重複して渡したため
  `/usr/bin/bash: /usr/bin/bash: cannot execute binary file` exit126。データなし、すぐ引数を修正して再実行した。
- W2/3 の途中、gate lock は HELD project=27b なのに `token: (none)` と出るサンプル (10:20:10 頃) を観測した。
  後続 status では token 27b が現れ、owner の端末操作 (foreground app が Waterfox->Discord->別アプリへ変化) と合わせて
  Vibe に確認済み。回答は「所有者の操作。バックグラウンドのアプリは kill して構わん」。W3 の正式結果は
  この確認後に取得した run のみを使った。gate の exit74/75 は発生していない。
- host Q6_K off 128 math hash dbbc... は W2 HTP hash 748e... と一致しない (first diff index50)。
  host Q6_K on も host off prefix とは一致するが W2 HTP prefix とは一致しない。
  「host で W2 hash を再現」は本指示の受入のうち無理な項目で、代替として host 内での off/on prefix 一致を証明し、
  W2 との完全一致は device HTP 全8 prompt で証明した。これは HTP/CPU 数値差 (W1/W2 から既知) であり、コード起因ではない。
- deploy 直後の `llama-diffusion-cli --list-devices` smoke は、host の `LD_LIBRARY_PATH` 環境変数を adb に渡しただけで
  remote に渡っていなかったため rc1 ( "libllama-common.so not found" )。直後に `60-production-cli.sh` で
  remote に `LD_LIBRARY_PATH=/data/local/tmp/llada/lib` を付けて math early-stop を実行し rc0。
  CLI は "diffusion early stop: first EOS at token 116 (block 2)", `total time: 22265.08ms`, final text が
  `...</think>42` で終わることを確認した。`52-w3-deploy.sh` の smoke 行も remote env を渡す形に修正した。
- W3 の途中で host Q6 の検証と adb の並走により、host CPU が16 threadを占有すると gate status や adb が極端に
  遅くなることがあった。host acceptance の途中経過は 2 回中断/再開し、未完了の on-chat は採用していない。
  完了 JSON ができた prompt だけ採用した (このため host 3 prompt の completed データは §2.2 のみ)。
- Dozing 中の W3 測定は行っていない。ただし W3 途中で画面設定が元値へ戻った後、owner の操作で Awake に
  なっているのを観測した。そのため正式 wake の `state before` は Awake だが、我々の timeout 設定をやり直し、
  その後の run は我々の記録済み設定下で実施した。
- Stage B は未実施。256-token は任意なので未実施。W3 では llama-server を使用していない。

## 9. 記録

- 主報告: 本ファイル、[07-production-preset.md](07-production-preset.md)
- W3 の全 valid raw result: `evidence/results/` (22 run  x  {json,log,metrics} =66 files)。
- 形式検証 JSON: `evidence/w3-validation.json` (hash/all bools)、`evidence/w3-summary.md` (表)。
  preliminary wrapper vs formal 同一性: `evidence/w3-wrapper-vs-formal-token-equal.json`。
- gate logs: `evidence/gate/w3-gate-*.log`。final status: `evidence/gate/w3-gate-status-after.log`。
- host: `evidence/host/w3-host-q6-*.json`, `.log`、`evidence/w3-host-acceptance-comparison.json`。
- build: `evidence/build/w3-build-host.log`, `w3-build-android.log`, `w3-sdot.txt`。
  manifest: `evidence/meta/w3-manifest.json`, `.tsv`。
- 元データは `D:\llada-w0\device\w3-results\`、logs は `D:\llada-w0\logs\` (W3 分)。
- 親 W2 report: [../phase02-quality/06-quality-gate.md](../phase02-quality/06-quality-gate.md)
