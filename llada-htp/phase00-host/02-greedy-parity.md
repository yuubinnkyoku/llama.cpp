# W0.1 greedy decode parity report

- 発行: 2026-12-19 (Vibe)
- 実施: DSH
- 判定: Vibe (未判定)
- ブランチ: `codex/llada-w0-arch`
- 前段 HEAD: `4b28d8d616351c2b446f6b13eee6e32f810d8a3d`
- greedy 実装コミット: `77bceaa6c`
- 作業ツリー: `D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0`

## 0. 結論

タスク F の greedy 経路は実装し、既定 off の回帰と greedy の seed 非依存は実行で確認した。タスク G は math と chat で最終トークン列・選択 position・選択 token・各 step の状態が参照と完全一致したが、**code は step 3 の僅差の confidence 比較で分岐が残った**。また math/chat でも confidence の数値そのものは BF16 reference と F32 CLI の丸め差で完全一致せず、最大 0.0234375 の差があった。

したがって DSH は W0.1 を **PASS としていない**。greedy の手続きは参照に合わせられたが、code の数値境界と confidence の実数値差が W0.1 残として残る。判定と W1 凍結は Vibe に委ねる。

| W0.1 受け入れ | DSH の所見 |
| --- | --- |
| F: 既定 off 回帰 + greedy seed 非依存 | 成立。旧 LLaDA 既定 off は `7715d440...`、greedy seed 1/2 は同一 `62a413...` |
| G: 3 prompt の最終列 + 中間 step 状態 | math/chat は position/token/state が完全一致。confidence は丸め差あり。code は step 3 で不一致 |
| H: 64 token, steps/block 8 | math/chat は崩壊なし。code は繰り返し崩壊。code を steps/block 16 にすると崩壊なし |
| コミット範囲 | examples/diffusion と llada-htp 配下のみ |
| push | この報告書コミットの後に `origin/codex/llada-w0-arch` へ push |

## 1. 実装した greedy 経路

### 1.1 CLI

- 新フラグ `--diffusion-greedy`、既定 off。
- 共有 argument parser は変更範囲外なので、[diffusion-cli.cpp](../../examples/diffusion/diffusion-cli.cpp) の `main()` の先頭でこの 1 フラグだけを拾い、残りを従来どおり `common_params_parse()` に渡す。
- `--diffusion-greedy` + `--temp > 0` はモデルロード前に exit 1。
- 追加の安全制限として、greedy は `--diffusion-algorithm 4` のときだけ許可し、それ以外は exit 1 にした。W0.1 の対象は confidence-based 経路のみで、algorithm 1/2/3 との組み合わせは未定義のため。
- 既定 off の argv は 1 個も削除しない。既定 off ではログ行も追加しない。
- README に `--diffusion-greedy` を追記した。[README.md](../../examples/diffusion/README.md)

### 1.2 token と confidence

[diffusion.cpp](../../examples/diffusion/diffusion.cpp) に `calculate_greedy_result()` を追加した。greedy 時は sampler chain の `llama_sampler_apply()` を一切通さず、mask position ごとに次を計算する。

1. raw F32 logits から最大値 `top1` と 2 番目 `top2` を求める。同値は最初の index を残す。
2. `sum = sum_i exp(logit_i - top1)` を計算し、`p = 1 / sum` を argmax token の confidence とする。
3. `p` を `ggml_fp32_to_bf16()` で BF16 に丸めてから `ggml_bf16_to_fp32()` で戻す。参照 `generate.py` の `F.softmax()` は BF16 logits に対して計算され、結果が BF16 になるため、この丸めを入れた。
4. transfer 選択は従来の confidence 降順、同値は index 昇順の comparator を共用する。greedy では `alg_temp` が付いていてもこの決定的経路を使う。

BF16 confidence 丸めは単なる化粧ではない。丸め無しの math では step 4 に参照の confidence が 1.0 と 0.99609375 の同値組を作り、CLI の F32 confidence が 0.9999 台でわずかに差を付けて順序が入れ替わった。BF16 で丸めると同じ同値組になり、CLI も index 昇順で参照と同じ `selected_positions` を出した。したがって「同じ dtype の confidence」を満たすにはこの丸めが必要だった。

### 1.3 trace callback

W0.1 の比較用に、greedy のときだけ次を出力する任意 callback を `diffusion.h` / `diffusion.cpp` に追加した。既定 off では nullptr で、呼ばれない。

- `greedy_candidates_callback`: その step の全 mask position について position、argmax token、confidence、top1 logit、top2 logit。
- `greedy_selection_callback`: その step で実際に transfer した position、token、confidence、top1 logit、top2 logit。

probe は [probe/diffusion-token-probe.cpp](../../llada-htp/phase00-host/probe/diffusion-token-probe.cpp) にこれらの record を JSON で保存する。W0.1 の比較は [scripts/compare_greedy_parity.py](../../llada-htp/phase00-host/scripts/compare_greedy_parity.py) が参照の `selected_positions` / `selected_tokens` / `selected_confidence` と `state_after` を CLI 側の `greedy_selections` / `step_tokens` に突き合わせる。

### 1.4 変えていないもの

- `--diffusion-steps` の割り算仕様（`max_length // block_length` が prompt block と空 block を含む）は触っていない。
- `var_generate`、EOS 早期停止、`<think>` 終端は触っていない。
- model 実装、ggml コア、Hexagon backend は触っていない。
- `llada-htp/phase00-host/01-host-parity.md` は訂正せず残した。

---

## 2. タスク F: 既定 off 回帰と greedy の seed 非依存

### 2.1 コマンド

既定 off（W0 と同じコマンド、フラグ無し）:

```powershell
llada-token-probe.exe -m D:\llada-w0\models\llada-8b-gguf\llada-8b.gguf `
  -p "What is 2 + 2? Answer briefly." `
  -ngl 0 -t 16 -c 128 -b 64 -ub 64 `
  --diffusion-block-length 32 --diffusion-steps 8 --diffusion-algorithm 4 `
  --temp 0 --top-k 0 --top-p 1.0 --seed 1234
```

greedy の seed 比較は同じコマンドに `--diffusion-greedy` を付け、`--seed 1` と `--seed 2` を別実行した。

### 2.2 結果

| 実行 | 生成トークン列 SHA256 | W0 baseline と一致 |
| --- | --- | --- |
| 既定 off、seed 1234 | `7715d4404a16aad130f188ae132cb53d359fa662ee7e37a5c95d682de3a8a81d` | はい。W0 の `old-baseline-after-tokens.json` と全 token 一致 |
| greedy、seed 1 | `62a41372a4c1d2bf0082713879166df2544b71d34cf36cd50233b99fc5ca042a` | seed 2 と完全一致 |
| greedy、seed 2 | 同 `62a41372a4c1d2bf0082713879166df2544b71d34cf36cd50233b99fc5ca042a` | seed 1 と完全一致 |

greedy の 2 seed は `output_tokens` だけでなく `greedy_selections` も同一。既定 off の結果は W0 のまま、greedy は seed ではなく logits だけに依存する。旧 LLaDA の greedy 表示は `2 + 2 equals 4.`。

ローカル evidence: [w01-old-default.json](evidence/w01/w01-old-default.json), [w01-old-default.log](evidence/w01/w01-old-default.log), [w01-old-greedy-seed1.json](evidence/w01/w01-old-greedy-seed1.json), [w01-old-greedy-seed2.json](evidence/w01/w01-old-greedy-seed2.json), [regression-summary.json](evidence/w01/regression-summary.json)。

### 2.3 追加のエラー確認

`--diffusion-greedy --temp 0.5` は exit 1、`--diffusion-greedy --temp 0 --diffusion-algorithm 1` も exit 1 を返した。[invalid-temp.log](evidence/w01/invalid-temp.log), [invalid-algorithm.log](evidence/w01/invalid-algorithm.log)。

---

## 3. タスク G: 3 prompt の parity 再判定

### 3.1 条件

- prompt は W0 の [three-prompts.json](prompts/three-prompts.json) と同じ 3 本（各 32 tokens）。
- `-ub 64`、`--diffusion-block-length 32`、`--diffusion-steps 16`、`--diffusion-algorithm 4`、`--diffusion-greedy`、`--temp 0`、`--seed 1234`。
- 前回と同じく `--diffusion-steps 16` は max_length 64 を 2 block に割った steps/block=8。参照は gen_length=32 の 1 block に `steps=8` を渡す（実効 steps/block を揃える）。
- 参照は transformers 5.2.0 + tied list-to-dict shim + mmap ローダーで、W0 と同じ `generate()`。code と chat は追加で 5.2.0 参照を取った。
- 最終列一致に加えて、各 step の `state_after`（token 列）、`selected_positions`、`selected_tokens`、`selected_confidence`、CLI 側 candidate top-2 logits を比較した。

実際の CLI probe 実行（prompt は 3 本を順に）:

```powershell
$env:PATH = 'D:\llada-w0\build-w0-probe\bin;' + $env:PATH
$exe = 'D:\llada-w0\build-w0-probe\llada-token-probe.exe'
$recs = Get-Content 'D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0\llada-htp\phase00-host\prompts\three-prompts.json' -Raw | ConvertFrom-Json
foreach ($id in 'math','code','chat') {
  $env:LLADA_PROBE_OUT = "D:\llada-w0\logs\w01-greedy-$id.json"
  & $exe -m 'D:\llada-w0\out\iLLaDA-8B-Instruct-BF16-run1.gguf' `
    -p ($recs | Where-Object id -eq $id).content -ngl 0 -t 16 -c 128 -b 64 -ub 64 `
    --diffusion-block-length 32 --diffusion-steps 16 --diffusion-algorithm 4 `
    --temp 0 --top-k 0 --top-p 1.0 --seed 1234 --diffusion-greedy
}
```

### 3.2 結果一覧

| prompt | 最終 32 tokens | selected position/token (全 8 step) | 各 step の state_after | confidence max abs diff | top1 logit max diff |
| --- | --- | --- | --- | ---: | ---: |
| math | 一致 | 一致 | 一致 | 0.0234375 | 0.1206417 |
| code | **不一致 15/32** | **step 3 から不一致** | **step 3 から不一致** | 0.46875 | 6.3630733 |
| chat | 一致 | 一致 | 一致 | 0.01953125 | 0.1217060 |

- math/chat の `selected_positions` と `selected_tokens` は全 8 step で完全一致し、全 `state_after` も一致した。参照の `selected_confidence` を BF16 値として比べると、CLI の F32 計算から BF16 丸めした値とは一致しない step がある。最大差は math 0.0234375（step 7、position 61: reference 0.451171875 / CLI 0.474609375）、chat 0.01953125（step 2、position 41: reference 0.416015625 / CLI 0.396484375）。
- つまり「同じ選択と状態遷移」は math/chat で成立したが、「confidence の数値完全一致」は成立していない。Vibe が confidence 一致を bit-exact に求めるなら G は未達である。
- code の最終不一致は 32 中 15 position。最初の最終出力差は generated index 13。最初の状態分岐は step 3 で、その step の書き込み位置は参照 `[44, 48, 50, 46]`、CLI `[44, 48, 50, 51]`。
- code は greedy 前に比べ、最初の最終差が index 10 → 13、不一致数 19/32 → 15/32 に減った。step 0-2 の state_after は完全一致し、分岐は step 3 まで後ろに寄った。手続き修正は効いている。

### 3.3 code の最初の分岐（step 3）

参照 `steps_trace[3]`:

```text
selected_positions = [44, 48, 50, 46]
selected_tokens    = [153, 26657, 1731, 387]
selected_confidence = [0.5390625, 0.33984375, 0.3359375, 0.3046875]
```

CLI `greedy_selections[3]`:

```text
positions    = [44, 48, 50, 51]
tokens       = [153, 26657, 1731, 571]
confidences  = [0.53125, 0.349609375, 0.333984375, 0.30859375]
```

CLI 側 candidate trace の分岐点:

```text
position 46: token 387, confidence 0.3046875, top1 15.012805, top2 14.6872959
position 51: token 571, confidence 0.30859375, top1 14.9238243, top2 14.7303019
```

参照側の position 46: `top1_token 387`, `top1_logit 15.0`, `top2_logit 14.625`, gap 0.375、confidence 0.3046875。CLI の position 46 は token も BF16 confidence も同じ `0.3046875` だが、position 51 の confidence が 1 BF16 ulp 高い `0.30859375` なので、CLI は 51 を先に確定し、参照は 46 を選んだ。参照の top1/top2 と CLI raw F32 の差は position 46 でそれぞれ +0.012805 / +0.062296、gap は 0.375 -> 0.3255091（差 -0.0494909）である。

この差は sigmoid や confidence 式の間違いではなく、BF16 との丸め境界での僅差に見える。greedy 実装の正しさは seed 非依存と、math/chat の全 step 一致で支持される。code の分岐は「CLI 側 raw F32 logits の top-2」を残したので、原因の最終判定を Vibe に渡す。

JSON: [w01-greedy-math.json](evidence/w01/w01-greedy-math.json), [w01-greedy-code.json](evidence/w01/w01-greedy-code.json), [w01-greedy-chat.json](evidence/w01/w01-greedy-chat.json), [w01-parity-math.compare.json](evidence/w01/w01-parity-math.compare.json), [w01-parity-code.compare.json](evidence/w01/w01-parity-code.compare.json), [w01-parity-chat.compare.json](evidence/w01/w01-parity-chat.compare.json), [greedy-parity-summary.json](evidence/w01/greedy-parity-summary.json)。

参照側:

```text
math reference = parity-math-gen32-tf520.json  (sha256 8a24eb62...)
code reference = parity-code-gen32-tf520.json  (sha256 a8051170...)
chat reference = parity-chat-gen32-tf520.json  (sha256 42e4783b...)
```

chat/code の参照 run は [w01-hf-parity-code-tf520.log](evidence/w01/w01-hf-parity-code-tf520.log), [w01-hf-parity-chat-tf520.log](evidence/w01/w01-hf-parity-chat-tf520.log) と [parity-code-gen32-tf520.json](evidence/w01/parity-code-gen32-tf520.json), [parity-chat-gen32-tf520.json](evidence/w01/parity-chat-gen32-tf520.json)。

### 3.4 数値精度についての補足

参照 logits は BF16 出力、llama.cpp の logits は F32 出力である。confidence を参照と同じ BF16 精度に合わせるため、CLI の F32 softmax は最後に BF16 へ丸めた。比較上、位置と token は一致しても confidence は完全には一致しなかった。

途中で logits 自体を BF16 に丸める実験もしたが、math の confidence 差は 0.0390625 に悪化し、code の分岐も直らなかったため採用しなかった。最終コードは raw F32 logits から softmax し、confidence だけを BF16 に丸める。

---

## 4. タスク H: 自然性の再確認

### 4.1 条件と結果

`-ub 96`、`--diffusion-block-length 32`、`--diffusion-steps 24`（max_length 96 / block 32 = 3、steps/block = 24/3 = 8）、生成 64 tokens。

```powershell
& $exe -m 'D:\llada-w0\out\iLLaDA-8B-Instruct-BF16-run1.gguf' `
  -p $prompt -ngl 0 -t 16 -c 160 -b 96 -ub 96 `
  --diffusion-block-length 32 --diffusion-steps 24 --diffusion-algorithm 4 `
  --temp 0 --top-k 0 --top-p 1.0 --seed 1234 --diffusion-greedy
```

code の倍増再試行は `--diffusion-steps 24` を `48` に変えた（steps/block 16）。probe の `LLADA_PROBE_OUT` は各 id の `w01-greedy-*-64.json` にした。

| prompt | steps/block | 結果 | 生成 SHA256 |
| --- | ---: | --- | --- |
| math | 8 | 崩壊なし。推論文として読める | `505d21f9990e06e6f3b223aa3fa4a46da0c8038390015dc5eb5b4f6ad6e1c34b` |
| chat | 8 | 崩壊なし。推論文として読める | `ada6b629053805276d7adfc19ccfdf4edf08654bc28f190d62f7bc42a186fc65` |
| code | 8 | **崩壊。`function function`, `def def def`, `two,,, two,,` の反復** | `c291cf9dac71ceb7d63257c35d336ed924dfa8f42f4493e8c5e5d2bdbabba433` |
| code | 16（`--diffusion-steps 48`） | **崩壊なし。`def add(a, b):` に向かう一貫した推論文** | `666c397dc65d6d71950889f0a7c2375e3bd5661554f5b662d1203747a59f14be` |

math の 64-token 出力は次のような途中までの推論で、繰り返しはない:

```text
<think>
Got it, let's see. The question is asking for 17 plus 25, and I need to calculate that. First, I remember that the ones digit addition is 7 + 5, which is 12. Then the tens digit is 1 + 2,
```

chat も `Say hello in one short sentence` の意図を読み、応答案を検討する過程で、64 tokens の上限により文の途中で切れるが、反復はない。code は steps/block 8 で崩壊し、steps/block 16 では崩壊しなかった。よって W0 の「steps 不足で崩壊」の負例は、少なくとも code では steps を倍にすることで解消する。3 本とも `<think>` の途中で切れるのは指示書どおり許容した。

W0.1 受け入れ H の「3 プロンプトとも 64 token・steps/block 8 で崩壊なし」は満たしていないが、「崩壊が残る場合に steps/block を倍増して切り分ける」は満たした。greedy 経路が一般に崩壊しているという所見は出ていない。W1 の自然性条件は Vibe 判定。

JSON: [w01-greedy-math64.json](evidence/w01/w01-greedy-math64.json), [w01-greedy-code64.json](evidence/w01/w01-greedy-code64.json), [w01-greedy-chat64.json](evidence/w01/w01-greedy-chat64.json), [w01-greedy-code64-s16.json](evidence/w01/w01-greedy-code64-s16.json), [naturalness-summary.json](evidence/w01/naturalness-summary.json)。

---

## 5. W1 への引き継ぎ

- `--diffusion-steps` の換算式: `実効 steps/block = steps / (ub / block_length)`。この仕様は変えていない。W1 の基準条件表でも prompt block を含む分母として明記する。
- W0.1 の parity 条件（prompt 32、gen 32、block 32、steps 16 → steps/block 8、temp 0、seed 1234、algorithm 4、greedy）は、math/chat は参照と同じ状態遷移、code は step 3 の数値 tie が残る。W1 測定条件として凍結するかは Vibe 判断。
- `var_generate`・EOS 早期停止・`<think>` 終端は W1 の設計事項のまま。W0.1 では触っていない。
- 参照ランナーは transformers 5.2.0 + in-memory tied shim + mmap ローダーを維持。W0 の 4.57.1 交叉確認は任意のまま。
- 上流 examples/diffusion は変更が続いている。W0.1 は fork 内実装。将来 rebase 時の衝突リスクとして残る。

## 6. 変更範囲とコミット

W0.1 で変更したファイル:

- [examples/diffusion/diffusion.cpp](../../examples/diffusion/diffusion.cpp)
- [examples/diffusion/diffusion-cli.cpp](../../examples/diffusion/diffusion-cli.cpp)
- [examples/diffusion/diffusion.h](../../examples/diffusion/diffusion.h)
- [examples/diffusion/README.md](../../examples/diffusion/README.md)
- [probe/diffusion-token-probe.cpp](../../llada-htp/phase00-host/probe/diffusion-token-probe.cpp)
- [scripts/compare_greedy_parity.py](../../llada-htp/phase00-host/scripts/compare_greedy_parity.py)
- この報告書と [evidence/w01/](evidence/w01/)

実装コミット: `77bceaa6c`。上記以外のコード（ggml、Hexagon、src/models、conversion、他モデル）は変更していない。

ビルドは W0 と同じ `D:\llada-w0\build-w0` と `D:\llada-w0\build-w0-probe` で、`llama-diffusion-cli` と `llada-token-probe` を再ビルドした（exit 0）。ログは [w01-build-final-cli.log](evidence/w01/w01-build-final-cli.log), [w01-build-final-probe.log](evidence/w01/w01-build-final-probe.log)。

## 7. 自己申告

- W0.1 も host のみ。端末 NX741J、adb、npu-gate は触っていない。
- 既定 off の argv と生成列は変えていない。greedy 時だけ新しい分岐と callback が有効。
- greedy は `--diffusion-algorithm 4` と `--temp 0` に限る自主制限を入れた。指示に明示のない組み合わせまで成功を主張しない。
- 途中で confidence の BF16 丸め、logits の BF16 丸めを試した。後者は効果がなく悪化したので採用しなかった（§3.4）。
- code prompt の W0.1 残の分岐には、CLI 側の全 mask candidate top-2 logit を probe から保存した。参照側の全候補 confidence は `steps_trace` に保存していないため、分岐位置 46 の参照 confidence と CLI の候補は比較できているが、位置 51 の参照 confidence は未記録である。判定には参照が 46 を選んだ事実と CLI の 51 の値を示した。
- `/help` の本文には `--diffusion-greedy` を追加していない。共有 argument parser を触らないコミット範囲を守るため、CLI のローカル前処理と README のみにした。
- 参照テストの `attention_mask` は既定の None を使った。公式 main の all-ones mask と logits が完全一致することを W0.1 中に追加確認したため、既存の参照 JSON はそのまま有効である（この確認は補助診断であり、参照の数値は変えない）。
- push はこの報告書コミットの後に行う。push が可能なら W0 と W0.1 の全コミットが origin の branch に載る。
