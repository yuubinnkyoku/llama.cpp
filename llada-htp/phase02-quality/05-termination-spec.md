# W2 termination and variable-length design (design only)

- 発行: 2026-12-20
- 前提: iLLaDA-8B-Instruct, BF16/Q6_K host reference, W2 HTP measurements
- この文書は仕様案であり、コードは実装していない。

## 1. 実際の端末 marker

iLLaDA の tokenizer metadata と実際の vocabulary を確認した結果:

| id | token | 意味 |
| ---: | --- | --- |
| 0 | `<[BOS]>` | beginning of sequence |
| 1 | `<[PAD]>` | padding |
| 2 | `<[EOS]>` | end of sequence |
| 5 | `<[MASK]>` | diffusion mask |
| 6 | `<[SEP]>` | separator (metadata name is `seperator_token_id`) |

- Vibe brief の literal `</md>` は、この iLLaDA tokenizer の vocabulary に存在しなかった。id6 の実体は `<[SEP]>`。W2 の有効出力 73 本を走査して id6 の出現は **0** だった。
- 実際に会話の応答を閉じるのは **`<[EOS]>` id2**。W2 の 128-token 出力では、回答の後に id2 が現れ、続けて id0 `<[BOS]>`、`user`、次の質問、`assistant` が生成された。
- したがって W3 の primary stop token は id2 とする。`</md>`/id6 を回答終端として扱う根拠は、この repo の tokenizer では見つからない。

参照: `D:\llada-w0\models\iLLaDA-8B-Instruct-hf\tokenizer_config.json` と W0 の `tokenizer.ggml.*` metadata。W2 の確認は `prompt_token_ids` と生成 token の id2/id6 count。

## 2. 参照実装の挙動

`D:\llada-w0\ref\LLaDA\generate.py` の iLLaDA 対応部分を読んだ結果:

### 2.1 fixed `generate()`

- `generate()` は `x` を prompt + mask で埋め、`num_blocks = gen_length // block_length`、`steps_per_block = steps // num_blocks` で全 block を最後まで回す。
- step の中で `EOS` を見つけても break しない。`logits_eos_inf` と `confidence_eos_eot_inf` は既定 false。
- 出力には EOS より後の token も残る。よって現在の llama-diffusion-cli の常に `max_length = n_ubatch` を全部生成する挙動と同じ問題を持つ。
- W2 の Q6_K s32 128-token run でも、EOS は chat=119, knowledge1=72, math=84 の generated index に初めて出て、その後の次 turn まで生成された（0-based generated index）。

### 2.2 `var_generate()`

`generate.py` の `var_generate` (rows 203-227) は block-by-block:

1. `x = prompt.clone()`
2. `gen_length // block_length` 回の loop で、毎回 `generate(..., gen_length=block_length, steps=steps, ...)` を呼ぶ。**steps は各 block にそのまま渡され、block 内の steps 数は減らない**。
3. 1 block を終えるたびに `x[prompt.shape[1]:]` を tokenizer decode (skip_special_tokens=False)。
4. `stop_tokens` が text に含まれていれば loop を break。`eval_illada.py` は `elem["until"]` に `tokenizer.eos_token` (`<[EOS]>` id2) を追加して渡す。
5. eval 側で decode 後に first stop string まで split する。

重要な点: **stop 検査は block の境界だけ**。block の途中で EOS が出ても、その block の全 steps を完了してから止まる。残り block は生成しないので、早く終わるほど block 数が減る。

## 3. W3 に提案する状態機械

### 3.1 最小・参照一致案 (recommended first)

まずは `var_generate` と同じ **block 境界停止**を実装する。

- state: `prompt_tokens`, `generated_tokens`, `block_index`, `steps_per_block`。
- block を今までの `diffusion_generate` と同じ step 数で生成する。ただし将来 block は最初から mask で埋めない。
- 各 block 完了後、generated token 列の **token id 2** を左から検索する。
- 最初の 2 を含む token までを answer とする。stop の後ろの token は内部 buffer に残っても出力 hash には入れない。
- EOS が見つかったら `block_index` を増やさず終了。見つからなければ次の block。

参照 eval は text の `stop_token` substring を見るが、W3 では token id 2 の完全一致検索の方が境界・Unicode 正規化の曖昧さがない。`until` のような追加 string stop を入れる場合は、stop string を tokenize して token 列の subsequence 検索にする案を併記する。

### 3.2 block の途中で EOS が出た場合の残 mask

W2 で EOS が block 内に出た例があるので、仕様を明示する。

- step 完了後に生成 token 列を検査し、最初の EOS の position `p` を見つける。
- その step で EOS と同時に選ばれた他の position が p より後にある場合も、確定済み token は破棄しない。ただし出力は p を含む answer までで切る。
- p より後ろの未確定 `<[MASK]>` は **追加の forward / 追加の unmask をしない**。配列を固定長で維持する必要がある場合だけ、内部の埋め草に pad token 1 を入れて `n_generated = p+1` を別に持つ。pad は text/hash/metrics に入れない。
- 既に確定した p より後ろの token も送信・decode しない。
- 早めに止めるほど、次の steps と block の予算を全部捨てられる。ただし「途中で EOS が出たが、本当に最終回答か」は diffusion の非自己回帰性のため別途検証が必要。

### 3.3 安全な二段階

- Stage A (reference-compatible): block 境界だけで止める。残余 mask は block 完成済みなので自然に全 token が存在する。stop 以降の token は trim。
- Stage B (optimization): step 単位でも EOS を検出して即 break。Stage A と同じ生成結果になることを prompt セットで確認してから有効化。EOS が step 途中で出ることは双方向 diffusion では将来の mask により上書きされたり消えたりする可能性があるので、A の結果との一致率を telemetry なしでは採用しない。

`var_generate` の block loop は 128-token なら max 4 block。W2 で current full-canvas `generate` は 4*32+1 trailing decode =129 forward。var_generate は max 4*32=128 forward で、EOS があればもっと少ない。

## 4. 早さの見積り (W2 Q6_K s32 128-token 実測)

W2 実測: Q6_K steps/block32, ub160, 128 token, n_forward=129 の internal total は
median 30,465.95 ms、mean 30,248.68 ms、mean per-forward 234.49 ms。
wall は mean 41,868.75 ms (load/HTP init込み)。

最初の EOS token の generated index (0-based):

| prompt | first EOS index | step_tokens snapshot | block-boundary forward | per-step forward | full | block-boundary saving | per-step saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| math | 84 | 85 | 96 | 85 | 129 | 33 (25.6%) | 44 (34.1%) |
| knowledge1 | 72 | 73 | 96 | 73 | 129 | 33 (25.6%) | 56 (43.4%) |
| chat | 119 | 120 | 128 | 120 | 129 | 1 (0.8%) | 9 (7.0%) |

- block-boundary stopping は forward 数 96/96/128 に減り、mean per-forward 234.49 ms でそれぞれ約 7.7/7.7/0.23 s 短い。
- step-level stopping なら forward 数 85/73/120、それぞれ約 10.3/13.1/2.1 s 短い。
- EOS が 128 token 中に出なかった他 5 prompt は 128 forward (current full-canvas 129 から 1 減るだけ)。early stop は sample 依存で、全 prompt に一律の短縮はない。
- wall の model load/HTP initialize 分は early stop で減らない。W1 の W1 wall minus internal は約 7-10 s。128-token total が約半数になる場合も、wall の改善率はもっと小さい。
- W3 実装後の受入には、停止 token 位置の一致 (block-boundary vs step-level)、final token列、EOS 後の token が消えていること、残 mask の処理を gate の実機テストで確認する必要がある。

## 5. 未確定事項

- id6 `<[SEP]>` の学習上の役割は実測からは不明。今の Instruct chat template では使われず、W2 の 73 有効出力で一度も生成されなかった。W3 で無理に stop に使わない。
- `.until` の dataset 側 stop strings (word-level) は iLLaDA の chat では EOS とは別に指定されうる。W3 の API では `stop_token_ids` と `stop_sequences` を分ける。
- EOS の存在は block 内で途中生成された段階では確定でない可能性。block-boundary の参照一致方式を先に採用する。
- 本記事の範囲は設計のみで、`llama-diffusion-cli` の実装・CLI 変更はしていない。
