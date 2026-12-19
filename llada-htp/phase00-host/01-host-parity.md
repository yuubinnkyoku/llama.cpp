# W0 host parity report: iLLaDA-8B-Instruct x llama.cpp llada

- 発行: 2026-12-19 (Vibe)
- 実施: DSH
- 判定: Vibe (未判定)
- ブランチ: `codex/llada-w0-arch`
- 作業ツリー: `D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0`
- コンバーターコミット: `8176d3dceff668401c1a74ea3c6bfe408379d4ec`

## 0. 結論

DSH の所見では、W0 の受け入れは **まだ PASS としない**。タスク A、B、C は成立し、タスク D の同一条件 2 run は完全一致した。一方、タスク E は 1 プロンプトで最終トークン列が一致したものの、別のプロンプトでは不一致になり、原因は llama-diffusion-cli の temp=0 のサンプリング意味論にあると切り分けた。参照実装の数値そのものではなく、CLI のデコード手順が参照の confidence-based greedy と一致していない。

| 受け入れ項目 | DSH の所見 | 主な証拠 |
| --- | --- | --- |
| A: ビルドと旧 LLaDA 生成 | 成立 | `llama-diffusion-cli` exit 0、旧 LLaDA が `2 + 2 = 4.` |
| B: GQA / tied 対応 | 成立。C++ の llada アーキは変更不要だった | ソース確認と実モデルのロード・生成 |
| C: BF16 変換の再現性 | 成立 | 2 回の変換が同一 SHA256、290 tensors |
| D: 3 プロンプト + 2 run | 2 run のトークン列一致は成立。自然性は限定付き | 32-token の後続は途中で切れる |
| E: transformers 参照 parity | math は最終列一致、code は不一致。判定待ち | 不一致は step 2、position 42、top-2 gap 0.125 |

### 0.1 判定待ちの中心

- [examples/diffusion/diffusion.cpp](../../examples/diffusion/diffusion.cpp) は、`temperature == 0` のとき `llama_sampler_init_temp()` をチェーンに追加しない。そのため `--temp 0` は貪欲選択ではなく、`llama_sampler_init_dist(seed)` が raw logits の softmax から乱数サンプリングする。
- 同ファイルの `confidence` は、サンプリング後の `cur_p.data[cur_p.selected].p` を使う。参照実装は `argmax(logits)` のトークンに対して、元の logits の softmax 確率を confidence に使う。両者は異なる。
- `--top-k 0 --top-p 1` を明示しても、この temp=0 の差は消えない。`--top-k 1` は全 position の confidence が 1 になるため、confidence 選択を壊す。
- 旧 LLaDA で同じ `--temp 0`、seed だけ 1 と 2 に変えるテストを行い、生成列が違うことを確認した（[old-temp0-seed-dependence.json](evidence/old-temp0-seed-dependence.json)）。これはモデル固有ではなく CLI の性質である。

このため、今回の math の最終一致は中間状態が 4 step で異なった後に再収束したもので、安定した parity とは言えない。W0 の意図した「temp 0 の confidence-based greedy と完全一致」は未成立と判断する。修正はデコード例の変更になり、W0 指示書のコミット範囲（`llada-htp/` と llada アーキ/converter の最小差分）の外なので、この作業では適用していない。判定と W1 凍結は Vibe に委ねる。

---

## 1. 基準、環境、上流差分

### 1.1 ブランチ基準

`origin/master` は `cf2edfd0709baf4b66802d2ab5e3dc71adf6616e` で、`6790357d4` を祖先に含まなかった。指示書の「fork master の Phase 84 系 tip」と実 ref が食い違ったため、Phase 84 の rebase 済み tip である `origin/codex/c84-rebase2` の `9043688685459ae63b5f133a8997aef68b4b12a4` を基準に `codex/llada-w0-arch` を切った。`6790357d4` はこの履歴に含まれる。

既存の汚れている `codex/w5-quant` 作業ツリーには触れず、別 worktree で作業した。端末 NX741J には一切アクセスしていない。adb も npu-gate も使っていない。

作業場所:

- repo worktree: `D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0`
- build: `D:\llada-w0\build-w0`
- token probe build: `D:\llada-w0\build-w0-probe`
- モデルと変換物: `D:\llada-w0\models`, `D:\llada-w0\out`

### 1.2 Host 環境

| 項目 | 値 |
| --- | --- |
| OS | Windows 11 Home 10.0.26300 build 26300, x64 |
| CPU | AMD Ryzen 7 5800HS, 8 cores / 16 logical |
| RAM | 42,311,286,784 bytes |
| GPU | RTX 3050 Laptop 4 GiB はあるが、W0 は CPU-only build、`-ngl 0` |
| CMake / Ninja | 4.4.4 / 1.12.1 |
| コンパイラー | MSVC 19.44.35230.0, cl 14.44.35207 |
| Python | 3.12.13 |
| グローバル torch / transformers | 2.15.0+cpu / 5.24.0 |
| 参照実行環境 | venv, torch 2.16.0+cpu, transformers 4.57.1 / 5.2.0, accelerate 1.16.0 |

詳細は [environment.txt](evidence/environment.txt)。参照環境の transformers の件は §6.5 と §8 に書く。

### 1.3 上流の llada 系更新

2026-12-19 に `git fetch upstream master` し、`upstream/master` = `79513e8fbb9d1d668b5d5f085789576aa077b061`（`6790357d4` から 264 commits）を確認した。`conversion/llada.py`, `src/models/llada.cpp`, `src/models/llada-moe.cpp`, `examples/diffusion` を触る commit は 0。`ILLaDA` の grep も src / conversion / examples では 0 件だった。上流 rebase の判断材料は [upstream-audit.txt](evidence/upstream-audit.txt) にある。fetch は ref を更新しただけで作業ツリーは変えていない。

---

## 2. タスク A: fork の host 健全性確認

### 2.1 ビルド

```powershell
cmake -S D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0 -B D:\llada-w0\build-w0 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON `
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
cmake --build D:\llada-w0\build-w0 --target llama-diffusion-cli -j 12
```

終了コード 0。`llama-diffusion-cli.exe` は `version: 1.1.1-dev (build 13246, commit 904368868)`、MSVC 19.44.35230.0 for Windows AMD64。`examples/diffusion/CMakeLists.txt` に `llama-diffusion` と `llama-diffusion-cli` の target がある。ビルドログは [w0-cmake-configure.log](evidence/w0-cmake-configure.log), [w0-build-baseline.log](evidence/w0-build-baseline.log)。

### 2.2 旧 LLaDA-8B-Instruct GGUF

使用した既存 GGUF: `am17an/LLaDA-8B-GGUF`、revision `a6838f02c1b0e3ff6d01aa7b21c45875e2847cea`、`llada-8b.gguf`、16,036,870,944 bytes。

SHA256:

```text
7d44e25ddc6432dde4890776a2c4381650f131e9de719e85d9b673170f1689ca
```

HF の LFS sha256 と一致した。この旧 GGUF は F16 (F16 226, F32 65) で、今回の iLLaDA 変換の BF16 とは型が違う。

生成コマンド（実際の CLI 実体）:

```powershell
D:\llada-w0\build-w0\bin\llama-diffusion-cli.exe `
  -m D:\llada-w0\models\llada-8b-gguf\llada-8b.gguf `
  -p "What is 2 + 2? Answer briefly." `
  -ngl 0 -t 16 -c 128 -b 64 -ub 64 `
  --diffusion-block-length 32 --diffusion-steps 8 --diffusion-algorithm 4 `
  --temp 0 --top-k 0 --top-p 1.0 --seed 1234
```

exit 0。出力は `2 + 2 = 4.`、実行ログは [w0-old-baseline.log](evidence/w0-old-baseline.log)。llada パスが host で動くことは確認できた。このプロンプトは 24 tokens、生成は 40 tokens、先生成トークン列 SHA256 は `7715d4404a16aad130f188ae132cb53d359fa662ee7e37a5c95d682de3a8a81d`（トークンだけのリストに対する値）。事前捕捉は [old-baseline-tokens.json](evidence/old-baseline-tokens.json)。

---

## 3. タスク B: GQA / tied と converter の確認

### 3.1 P1: GQA

**既存の llada C++ 実装で対応済み。** [src/models/llada.cpp](../../src/models/llada.cpp) の 39 行は `create_tensor_qkv(..., n_embd_k_gqa, n_embd_v_gqa, 0)` を呼び、104-105 行は `build_qkv(..., n_head_kv, il)` を使う。GQA の次元は `n_head_kv` から導かれる。基本の converter は `num_key_value_heads` を `llada.attention.head_count_kv` に書く。

実証: 変換後 GGUF のメタキーは `llada.attention.head_count_kv = 8`。`blk.N.attn_k.weight` と `attn_v.weight` は全 32 層で `[4096, 1024]` になり、ロードして生成できた。C++ のアーキ変更は不要だった。

### 3.2 P2: tied embedding

**C++ 実行時は対応済み。converter に 1 点必要だった。** [src/models/llada.cpp](../../src/models/llada.cpp) の 26-32 行は `output` を `TENSOR_NOT_REQUIRED` で作り、欠けていれば `token_embd.weight` を `TENSOR_DUPLICATED` で output に使う。実際、変換後の iLLaDA GGUF には `output.weight` がなく、ロードと生成が成功した。

一方、元の `conversion/llada.py` は `tie_word_embeddings=true` の `lm_head.weight` を落とさなかった。そのままだと output が重複して保存される。今回、tied のとき `lm_head.weight` / `model.lm_head.weight` を skip する最小変更を入れた。結果は 290 tensors（旧 LLaDA は 291。差は `output.weight` の有無だけ）。

### 3.3 P3: converter の iLLaDA 対応

変更前は `ILLaDAForCausalLM` が登録されておらず、メタデータも旧 LLaDA のフィールド名（`max_sequence_length`, `mlp_hidden_size`, `d_model`）にフォールバックしていた。iLLaDA では次の問題があった:

- `general.architecture` 用の converter クラスが見つからない
- context が 4096、FFN が 12288 に誤変換される（実際は 8192 / 14336）
- `tokenizer.ggml.mask_token_id` がない（iLLaDA は 5）
- iLLaDA を旧 LLaDA と同じ `add_bos_token=true` にすると、chat template 内の BOS と合わせて BOS が二重になる
- tied の `lm_head.weight` を保存してしまう

入れた最小変更は 2 ファイルのみ:

- [conversion/__init__.py](../../conversion/__init__.py): `ILLaDAForCausalLM` を `llada` にマップ
- [conversion/llada.py](../../conversion/llada.py): `ILLaDAForCausalLM` を登録、標準 hparam 名を優先し旧フィールドがある時だけ旧値を上書き、iLLaDA 用に mask 5 と add_bos false を設定、tied `lm_head.weight` を skip

この変更はコミット `8176d3dceff668401c1a74ea3c6bfe408379d4ec` に入れた。C++ のモデル・グラフ、ggml コア、Hexagon backend は変更していない。

### 3.4 旧 LLaDA 回帰

converter 変更後に同じ旧 GGUF・同じプロンプト・同じ seed で再実行した。入力 token 列と全出力 token 列は事前実行と完全一致し、生成トークン列の SHA256 は再び `7715d4404a16aad130f188ae132cb53d359fa662ee7e37a5c95d682de3a8a81d` だった（[old-baseline-after-tokens.json](evidence/old-baseline-after-tokens.json), [old-baseline-tokens.json](evidence/old-baseline-tokens.json)）。旧 LLaDA の実行結果は不変。

---

## 4. タスク C: iLLaDA-8B-Instruct の BF16 GGUF 変換

### 4.1 入力

- repo: `GSAI-ML/iLLaDA-8B-Instruct`
- revision: `5769f049224b2cff61106ebce0429ede5deeb434`
- snapshot は repo 外 `D:\llada-w0\models\iLLaDA-8B-Instruct-hf`
- 重み 4 shard の LFS SHA256 はすべて HF の manifest と一致（[illada-shard-verify.json](evidence/illada-shard-verify.json)）
- 重みは repo に置いていない。再配布もしていない。

### 4.2 変換コマンド

2 回とも同じコマンド、別の outfile。

```powershell
python D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0\convert_hf_to_gguf.py `
  D:\llada-w0\models\iLLaDA-8B-Instruct-hf `
  --outtype bf16 `
  --outfile D:\llada-w0\out\iLLaDA-8B-Instruct-BF16-run1.gguf

python D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0\convert_hf_to_gguf.py `
  D:\llada-w0\models\iLLaDA-8B-Instruct-hf `
  --outtype bf16 `
  --outfile D:\llada-w0\out\iLLaDA-8B-Instruct-BF16-run2.gguf
```

両方 exit 0。ログは [w0-convert-run1.log](evidence/w0-convert-run1.log), [w0-convert-run2.log](evidence/w0-convert-run2.log)。ログに `Skipping tied output layer 'lm_head.weight'`、context 8192、FFN 14336、head_count 32、head_count_kv 8 が出ている。

### 4.3 出力と再現性

| | run 1 | run 2 |
| --- | ---: | ---: |
| サイズ | 15,236,840,960 bytes | 15,236,840,960 bytes |
| SHA256 | `b019b3e3de7bc5c3c0c7e0d0f68572b6f1ef491bd6c4649a6b0cdf2b67d67131` | 同左 |

2 回の SHA256 は一致（[conversion-hashes.json](evidence/conversion-hashes.json)）。テンソル数は 290（BF16 225, F32 65）、メタキーは 40。BF16 の重み本体は 225 テンソル。F32 は norm など 65 テンソル。完全なキー一覧、全テンソルの shape と type は [gguf-illada.md](evidence/gguf-illada.md) と [gguf-illada.json](evidence/gguf-illada.json) にある。旧 LLaDA の一覧は [gguf-old.md](evidence/gguf-old.md) / [gguf-old.json](evidence/gguf-old.json)。

### 4.4 旧 LLaDA との arch-facts 差分

| 項目 | 旧 LLaDA-8B-Instruct (am17an GGUF) | iLLaDA-8B-Instruct (今回 BF16) |
| --- | ---: | ---: |
| `llada.block_count` | 32 | 32 |
| attention heads | 32 | 32 |
| KV heads (`llada.attention.head_count_kv`) | キーなし（MHA 32 扱い） | 8 |
| context length | 4096 | 8192 |
| embedding length | 4096 | 4096 |
| FFN length | 12288 | 14336 |
| vocab size | 126464 | 155136 |
| RoPE dim | 128 | 128 |
| RoPE freq base | 500000 | 10000 |
| `tokenizer.ggml.mask_token_id` | 126336 | 5 |
| `tokenizer.ggml.add_bos_token` | true | false |
| `tokenizer.ggml.pre` | bailingmoe | seed-coder |
| `output.weight` | あり | なし（tied: `token_embd.weight` を使用） |
| tensor 数 | 291 | 290 |
| dtype | F16=226, F32=65 | BF16=225, F32=65 |
| license metadata | mit | apache-2.0 |

旧から増えたメタキー: `general.finetune`, `llada.attention.head_count_kv`, `tokenizer.ggml.clean_spaces`, `tokenizer.ggml.normalizer.nfc`, `tokenizer.ggml.seperator_token_id`（後者は既存の綴り）。`chat_template`, `tokenizer.ggml.tokens`, `tokenizer.ggml.token_type`, `tokenizer.ggml.merges` は内容が変わる。

形状が変わったテンソルは 161:

- `blk.N.attn_k.weight`, `blk.N.attn_v.weight` 32 層 x 2 = 64 tensor: `[4096, 4096]` -> `[4096, 1024]`
- `blk.N.ffn_{gate,up}.weight` は `[4096, 14336]`、`ffn_down.weight` は `[14336, 4096]`。32 層 x 3 = 96 tensor
- `token_embd.weight`: `[4096, 126464]` -> `[4096, 155136]`

225 tensor の dtype が F16 -> BF16 に変わり、旧にだけあった `output.weight` が消えた。他は同じ名前・同じ形。`llada.attention.head_count_kv` の欠落は旧 GGUF のメタデータ側の事実で、llama.cpp は旧 LLaDA の 32/32 MHA としてロードできる。

### 4.5 tokenizer の確認

iLLaDA の chat template で 32 tokens に揃えたプロンプトを 3 本作り（[three-prompts.json](prompts/three-prompts.json)）、HF tokenizer の `prompt_token_ids` と `llama-tokenize --ids` の出力を比較した。3 本とも完全一致（[tokenizer-check.json](evidence/tokenizer-check.json), [tokenize-math.txt](evidence/tokenize-math.txt), [tokenize-code.txt](evidence/tokenize-code.txt), [tokenize-chat.txt](evidence/tokenize-chat.txt)）。iLLaDA は `<[BOS]>` を含む chat template なので、converter で `add_bos_token=false` にした効果も確認できた。

---

## 5. タスク D: llama-diffusion-cli での iLLaDA 生成

### 5.1 使った条件

3 プロンプトとも chat template 後の入力は 32 tokens（B=32 の倍数にした）。`-ub 64` は最大系列長なので、生成は 32 tokens。条件:

```text
--diffusion-block-length 32 --diffusion-steps 16 --diffusion-algorithm 4
--temp 0 --top-k 0 --top-p 1.0 --seed 1234
-ngl 0 -t 16 -c 128 -b 64 -ub 64
```

`--top-k` と `--top-p` を明示したのは、CLI の既定が top_k=40, top_p=0.95 で、参照の full softmax と余計な差を作るため。`top_k=0, top_p=1` にしても、§6 の temp=0 の差は残る。

実際のモデル: `D:\llada-w0\out\iLLaDA-8B-Instruct-BF16-run1.gguf`（run1 と run2 は同一 SHA256）。

### 5.2 3 プロンプト

内容は [three-prompts.json](prompts/three-prompts.json)。32 tokens の生成結果はすべて `<think>` の途中で終わる（[illada-math-probe.json](evidence/illada-math-probe.json), [illada-code-probe.json](evidence/illada-code-probe.json), [illada-chat-probe.json](evidence/illada-chat-probe.json)）。

| id | 出力（生成 32 tokens） | 生成トークン列 SHA256 |
| --- | --- | --- |
| math | `<think>\nGot it, let's see. The question is asking for 17 plus 25. I need to add those two numbers.` | `8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6` |
| code | `<think>\nGot it, let's see. problem is to write a Python function called add that returns the sum of two integers. First need I need` | `1c886e79859cad03bb219d9cf3205081d59337fa4c147695146ff039dcd4e26a` |
| chat | `<think>\nGot it, let's see. The previous user asked "Say hello in one short sentence. Please answer concisely. Give only the final` | `9aade687019f72be0b38c0efb9d18931d50baf9003db48ff4dafe4b5989ab0a4` |

32 tokens の範囲では壊れた反復やトークン漏れは見ていない。ただし 3 本とも文の途中で切れており、EOS にも到達していない。この予算では「応答の自然性」を完了条件として確認したとは言えない。32-token 条件は parity 用の短い足場であり、自然な回答長の評価には使えない。

補足の失敗記録: 自然性確認のため math を `-ub 96 --diffusion-steps 12`（max_length/block=3 なので実質 4 steps/block）で 64 tokens 生成したところ、`5` の壊れた反復になった（[illada-math64-probe.log](evidence/illada-math64-probe.log), [long-math-negative.json](evidence/long-math-negative.json)）。step 予算を増やさず出力長だけ増やすと崩れる、という負の結果として記録する。これは採用条件ではなく、自然性の確認は W0 残である。

### 5.3 2 run と実 CLI の確認

math を同じコマンド・同じ seed でもう一度実行した。入力・全出力トークン列・生成列は完全一致:

```text
generated_tokens_sha256 = 8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6
full_tokens_sha256      = a77ec4b86a9bca5264a6d7b6b6bc9feed05f2eee6c9ec1319b77576aaeec1c3f
```

[math-two-run-comparison.json](evidence/math-two-run-comparison.json) に両 run の比較がある。

同じ条件で未改造の `D:\llada-w0\build-w0\bin\llama-diffusion-cli.exe` も実行し、exit 0、上記 math と同じ表示だった（[w0-illada-math-real-cli.log](evidence/w0-illada-math-real-cli.log)）。個々の run のトークン列は、同じ `diffusion-cli.cpp` を包んでトークンを保存する probe バイナリ（[probe/](../../llada-htp/phase00-host/probe)）で取得した。probe は生成関数の呼び出し前後だけをラップし、CLI の引数解析・テンプレート・トークン化・表示はそのまま使う。

---

## 6. タスク E: HF transformers 参照実装との parity

### 6.1 実行した参照

- repo: `https://github.com/ML-GSAI/LLaDA`, commit `9182493720ed723ef8031210d85959364e51cbe0`
- 関数: `generate.py` の `generate()`（固定長、mask_id=5 を明示）
- model: `GSAI-ML/iLLaDA-8B-Instruct` revision `5769...`
- 環境: transformers 4.57.1 と 5.2.0 の両方で math を確認（torch 2.16.0+cpu, BF16, trust_remote_code）
- 同じ prompt token IDs、同じ seed=1234、temperature=0, cfg=0, remasking=low_confidence, block_length=32
- CLI の `--diffusion-steps 16` は `max_length=64` を 2 block に割るため steps/block=8。参照は gen_length=32 -> 1 block なので `steps=8` を渡した。つまり「実効 steps/block=8」を揃えた。CLI の生の steps 数と参照の steps 引数は、CLI の割り算仕様のため同じ値にならない（§7）。

参照実行コマンド（math）:

```powershell
D:\llada-w0\venv-hfref-457\Scripts\python.exe `
  D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0\llada-htp\phase00-host\scripts\hf_parity.py `
  --model D:\llada-w0\models\iLLaDA-8B-Instruct-hf `
  --reference-repo D:\llada-w0\ref\LLaDA `
  --prompt-json D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0\llada-htp\phase00-host\prompts\three-prompts.json `
  --prompt-id math --gen-length 32 --steps 8 --block-length 32 --seed 1234 `
  --cli-json D:\llada-w0\logs\illada-math-probe.json `
  --out D:\llada-w0\logs\parity-math-gen32.json --threads 16
```

code は `--prompt-id code`、対応する CLI JSON と out を変えて同じ条件で実行した。

### 6.2 math の結果

- 参照生成トークン列（32）と CLI 生成列は完全一致: SHA256 `8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6`
- ただし、**中間ステップのトークン状態は一致しない**。最初の差は step 2、prompt position 43 と 46。
- step 2 の参照 selected は positions 40,41,42,46（tokens 918,2059,141,13883）。position 46 の参照 top1 logit = 16.625、top2 = 15.4375、gap = 1.1875。CLI は position 46 を mask のまま、position 43 に token 708 を置いた。4 step で状態が異なり、最終 32 tokens に再収束した。
- したがって「最終トークン列一致」は満たすが、参照の confidence 選択手順と同じ過程ではない。※採否は Vibe。

JSON: [parity-math-gen32.json](evidence/parity-math-gen32.json), [illada-math-probe.json](evidence/illada-math-probe.json)。

### 6.3 code の結果（不一致）

- 最終生成列は 32 中 19 position が不一致。最初の差は生成 index 10（prompt position 42）。
- step 2 の position 42 で、参照 top1 token = **735**, logit = **18.375**、top2 logit = **18.25**、**top-2 logit gap = 0.125**。CLI は token **141** を置いた。
- step 2 の状態は position 42 だけで異なる。その後 6 step で状態がずれ、最終列は 19 position が違う。
- 参照生成列 SHA256 = `a80511708cd72afc0c2b2cdde698d55a39cd068e189ee241c70aed54e5ebd570`、CLI 生成列 SHA256 = `1c886e79859cad03bb219d9cf3205081d59337fa4c147695146ff039dcd4e26a`。

JSON: [parity-code-gen32.json](evidence/parity-code-gen32.json), [parity-summary.json](evidence/parity-summary.json)。この top-2 gap は、参照の step 2 の logits の差であり、CLI 側の logits 値ではない。

### 6.4 原因の切り分け

1. 参照実装の step 2 の position 42 は top1 735 と top2 の差が 0.125 の僅差である。
2. CLI は temp=0 でも、[diffusion.cpp](../../examples/diffusion/diffusion.cpp) のサンプラーが temp を追加しないため、argmax ではなく seed 付き dist sampling を行う。このため「同じ seed の参照」と「別のサンプル」が起きる。
3. CLI の confidence はサンプラー通過後の確率であり、参照の「元 logits の argmax 確率」と違う。CLI は top-k/top-p の既定値も闇雲に効くので、今回の比較では明示的に 0/1 にした。それでも temp=0 の差は残る。
4. 直接の再現: 旧 LLaDA で `--temp 0 --top-k 0 --top-p 1` のまま seed 1 と 2 を比較すると、生成列は不一致だった（§0.1 の JSON）。seed を変えただけで変わることは、temp=0 が claim した greedy ではないことの実行証拠。

### 6.5 参照側の環境について（自己申告）

指示の「transformers>=5.2.0」をそのまま試したところ、配布されている `modeling_illada.py` の `_tied_weights_keys = ["lm_head.weight"]` が transformers 5.x の `get_expanded_tied_weights_keys()` と合わず、`AttributeError: 'list' object has no attribute 'keys'` でロードできなかった。5.24.0 と 5.2.0 の両方で起きた。

また、ふつうの `from_pretrained` は Windows の 42 GB 環境で commit 不足により access violation した。最終的には、参照クラスを空 weight で作り、safetensors の重みを読み取り専用 mmap にして `load_state_dict(assign=True)` する検証用ローダーに置き換えた（`hf_parity.py` の `load_mmap_model`）。transformers 5.x では `_tied_weights_keys` を `{"lm_head.weight": "model.embed_tokens.weight"}` に直す in-memory shim も足した（保存ファイルは変更していない）。

この mmap ローダー + tied shim で **transformers 5.2.0** もロードに成功し、math の参照 `generate()` は transformers 4.57.1 と同一の生成列 SHA256 (`8a24e...4c6`) を出した。4.57.1 の実行では shim は不要だった。したがって指示の >=5.2.0 環境でも、shim とメモリ対策を加えれば参照を実行できる。code の不一致比較は 4.57.1 で取ったが、math の数値は両バージョンで同じ。参照 JSON の `reference` には torch / transformers バージョンと `tied_weight_shim` が保存されている。5.2 のログと JSON は [w0-hf-parity-math-tf520.log](evidence/w0-hf-parity-math-tf520.log), [parity-math-gen32-tf520.json](evidence/parity-math-gen32-tf520.json)。

---

## 7. P4: iLLaDA の参照デコードと llama-diffusion-cli の差分表

参照側は `generate.py` の固定長 `generate()`（95-200 行）と `var_generate()`（204-227 行）、`eval_illada.py`（403-427 行）。CLI 側は [diffusion.cpp](../../examples/diffusion/diffusion.cpp) と [diffusion-cli.cpp](../../examples/diffusion/diffusion-cli.cpp)。

| 項目 | HF 参照 | llama-diffusion-cli | 今回の影響 |
| --- | --- | --- | --- |
| prompt | 公式 main は chat template -> tokenizer(add_special_tokens=False) | 常に GGUF chat template、common_tokenize(add_special_tokens=true) | converter の add_bos=false で 3 prompt とも ID 完全一致 |
| mask token | 引数 `mask_id=5` | `tokenizer.ggml.mask_token_id=5` | 一致 |
| 初期 canvas | `prompt + gen_length` すべて MASK | `max_length=n_ubatch`。prompt 後を全部 MASK | 固定長 `generate` とは同型。ただし gen=ub-prompt |
| block 数 | `gen_length // block_length` | `max_length // block_length`（prompt を含む） | prompt 32/ub64/B32 では参照 1、CLI 2（1 つは空） |
| step 分割 | 上記で割る | 上記で割る | CLI の実効 steps/block は `steps / (ub/B)`。参照と同じにするには換算が必要 |
| block 内 transfer | base + remainder を先頭 step に配る | 同じ式 | 同じ、steps/block が同じなら |
| temp=0 の token | `argmax(logits)`（Gumbel noise 無し） | temp sampler を追加しない。dist sampler が full softmax から seed 付きサンプリング | **不一致の主因**。seed 依存 |
| confidence | `softmax(logits)[argmax]` | sampler 適用後の `cur_p[selected].p`（argmax 無保証） | **不一致の主因** |
| top-k / top-p | 無し | 既定 top_k=40, top_p=0.95。今回 0/1 を明示 | 明示しないとさらに差 |
| transfer 選択 | 参照 `torch.topk` | confidence 降順、同値は index 昇順 | 通常は同じ、同値時は処理系依存 |
| 未来 block の mask | 固定長 `generate` は全 MASK を含む。`var_generate` は 1 block ずつ追加 | 常に全 max_length を MASK で先埋め | 固定長 generate とは同型、var_generate とは不一致 |
| EOS 早期停止 | `generate` はしない。`var_generate` は decode 文字列に stop_tokens（EOS 含む）が現れたら block を止める | しない。固定長まで生成し、EOS を含む列を返す | 大きな semantic 差分。iLLaDA の var 経路とは未一致 |
| variable length | `var_generate` あり | なし（`--diffusion-steps` 固定、EOS 停止なし） | W1 の速度比較前に定義が必要 |
| `<think>` 終了 | `generate.py` に end_think boost がある（任意） | 該当機能なし | 今回の 32-token 出力は `<think>` 途中 |
| positive temp | Gumbel noise を float64 で加え argmax | top-k/top-p/temp/dist のチェーン | temp>0 の parity は W0 の対象外 |

CLI の `max_length` は `params.n_ubatch`（diffusion-cli.cpp の 205 行附近）、`num_blocks` は `params.max_length / params.block_length`（diffusion.cpp 165-170 行附近）。`block_start` / `block_end` は `n_input` から始まる（178-182 行）。そのため prompt 長が block 境界に合わない場合、最後の block が途中で切れるたり空 block が回る。今回の 32-token prompt は B=32 に揃えたので、この境界ずれだけは避けた。

P4 の見方: 参照の「固定長 generate + prompt 32 + gen32」に対しては、API の意味論は完全一致ではないが、block を 1 つだけにしたため canvas と block 規則は近づけた。一方、`var_generate`・EOS 早期停止・variable length は CLI に実装がない。W0 の parity はこの固定長 `generate` だけの比較であり、iLLaDA の eval 経路そのものの一致ではない。

---

## 8. W0 残と、Vibe に判断してほしいこと

1. **decode 意味論を直すか、W0 の比較条件を変えるか。** temp=0 で argmax token を選び、confidence は元 logits の full softmax から計算する必要がある。top_k/top_p/temp はこの計算に混ぜない。例: `--diffusion-steps` の評価用に greedy sampler を足す、など。これは `examples/diffusion` の変更なので今回はコミットしていない。
2. **steps/block の割り算を参照と同じにするか、融通できる引数にするか。** 現在は prompt block と空 block も `max_length // block_length` の分母に入る。W1 の条件を凍結する前に、CLI の `--diffusion-steps` が何を意味するのか確定する必要がある。
3. **var_generate / EOS / `<think>`。** 固定長 `generate` の token 列一致は、iLLaDA の `var_generate`、EOS 停止、`end_think_logit_boost` とは別物。W1 の応答停止条件を作る前に、どの参照経路を正とするか決める必要がある。
4. **自然性の確認は未完了。** 32-token では自然な reasoning の書き出しだが途中で切れる。4 steps/block の 64-token 追試は反復崩壊した。十分な steps/block の長い応答で、3 プロンプトの最終回答までを見る必要がある。
5. **参照環境。** 指示の transformers >=5.2.0 は、モデルの `_tied_weights_keys` が list であるため素の `from_pretrained` では失敗した。tied の list-to-dict shim と mmap ローダーで 5.2.0 でも math は再現した。5.x を標準にするなら、この shim を参照ランナーに常設するか、4.57.1 を許容するかを決めてほしい。

今回の条件を W1 の基準へ凍結するかは Vibe 判断。少なくとも code の不一致と temp=0 の seed 依存が残っている状態で「parity 済み」としては凍結しないことを勧める。

---

## 9. 事故・逸脱・自己申告

- fork の `origin/master` は Phase 84 の rebase 済み tip ではなかった。指示の基準を優先し、`codex/c84-rebase2` tip から切った（§1）。
- 端末 NX741J、adb、npu-gate には触れていない。ggml コアと Hexagon backend の変更はない。
- モデル取得で HF Xet のダウンロードが 0 bytes のまま進まない時間があった（ログ上はその後 partial を保持）。一時 Xet を止めて aria2 で HTTP range 取得し、SHA256 検証後に canonical な shard 名へ移動した。最終的な 4 shard は HF LFS SHA256 と一致。
- 参照モデルは通常の `from_pretrained` では Windows の commit 不足で access violation した。また transformers 5.x の tied weight API と合わなかった。検証は参照クラスを直接使い、safetensors を読み取り専用 mmap でロードした。モデルの数値は変えていない。math は torch 2.16.0+cpu / transformers 4.57.1 と 5.2.0（tied shim あり）の両方で同一結果、code の比較は 4.57.1。
- prompt ファイルを Windows の text mode で書いた時は `\n` が `\r\n` に変わり、llama-tokenize が CRLF を 1 token として認識した。`write_bytes` で LF のまま保存して再確認し、HF token ID と一致した。最終 evidence は LF。
- LLM 仕様の `--temp 0` は、この fork の diffusion CLI では greedy ではない。この事実は公開する。生成結果の最終列が math で一致したことは、上記のとおり再現性のある正しい経路を示すものではない。
- 追加の長文生成（4 steps/block, 64 tokens）は壊れた反復を出した。これも省略せず残した。

---

## 10. 証拠ファイル

- 環境と基準: [environment.txt](evidence/environment.txt), [upstream-audit.txt](evidence/upstream-audit.txt), [hf-snapshot-manifest.json](evidence/hf-snapshot-manifest.json), [illada-shard-verify.json](evidence/illada-shard-verify.json)
- ビルド: [w0-cmake-configure.log](evidence/w0-cmake-configure.log), [w0-build-baseline.log](evidence/w0-build-baseline.log), [w0-probe-configure.log](evidence/w0-probe-configure.log), [w0-probe-build.log](evidence/w0-probe-build.log)
- 旧 LLaDA: [w0-old-baseline.log](evidence/w0-old-baseline.log), [old-baseline-tokens.json](evidence/old-baseline-tokens.json), [old-baseline-after-tokens.json](evidence/old-baseline-after-tokens.json), [old-temp0-seed-dependence.json](evidence/old-temp0-seed-dependence.json)
- 変換: [w0-convert-run1.log](evidence/w0-convert-run1.log), [w0-convert-run2.log](evidence/w0-convert-run2.log), [conversion-hashes.json](evidence/conversion-hashes.json)
- Ark facts: [gguf-old.md](evidence/gguf-old.md), [gguf-old.json](evidence/gguf-old.json), [gguf-illada.md](evidence/gguf-illada.md), [gguf-illada.json](evidence/gguf-illada.json)
- tokenizer: [tokenizer-check.json](evidence/tokenizer-check.json), [tokenize-math.txt](evidence/tokenize-math.txt), [tokenize-code.txt](evidence/tokenize-code.txt), [tokenize-chat.txt](evidence/tokenize-chat.txt)
- 生成と 2 run: [illada-math-probe.json](evidence/illada-math-probe.json), [illada-code-probe.json](evidence/illada-code-probe.json), [illada-chat-probe.json](evidence/illada-chat-probe.json), [illada-math-probe-run2.json](evidence/illada-math-probe-run2.json), [math-two-run-comparison.json](evidence/math-two-run-comparison.json), [w0-illada-math-real-cli.log](evidence/w0-illada-math-real-cli.log)
- 参照 parity: [parity-math-gen32.json](evidence/parity-math-gen32.json), [parity-code-gen32.json](evidence/parity-code-gen32.json), [parity-summary.json](evidence/parity-summary.json), [w0-hf-parity-math.log](evidence/w0-hf-parity-math.log), [w0-hf-parity-code.log](evidence/w0-hf-parity-code.log), [parity-math-gen32-tf520.json](evidence/parity-math-gen32-tf520.json), [w0-hf-parity-math-tf520.log](evidence/w0-hf-parity-math-tf520.log)
- 負の自然性テスト: [illada-math64-probe.log](evidence/illada-math64-probe.log), [long-math-negative.json](evidence/long-math-negative.json)
- tool: [probe/CMakeLists.txt](probe/CMakeLists.txt), [probe/diffusion-token-probe.cpp](probe/diffusion-token-probe.cpp), [scripts/hf_parity.py](scripts/hf_parity.py), [scripts/inspect_gguf.py](scripts/inspect_gguf.py), [scripts/prepare_prompts.py](scripts/prepare_prompts.py), [scripts/compare_run_tokens.py](scripts/compare_run_tokens.py)

注: ログ内の時刻は実行環境のローカル時刻 (Asia/Tokyo)。W0 では速度の良否を論じず、実行時間は状態確認の参考値としてのみ記録した。
