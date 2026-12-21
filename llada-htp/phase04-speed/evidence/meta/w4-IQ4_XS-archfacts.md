# GGUF arch facts: iLLaDA-8B-Instruct-IQ4_XS-run1.gguf

- path: `D:\llada-w0\out\w4_quants\iLLaDA-8B-Instruct-IQ4_XS-run1.gguf`
- size: 4294016512 bytes
- sha256: `c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346`
- gguf_version: 3
- tensors: 290 (F32=65, IQ4_XS=188, Q5_K=36, Q6_K=1)
- metadata keys: 40

## Metadata

| key | type | count | value |
| --- | --- | ---: | --- |
| GGUF.kv_count | UINT64 | 1 | `37` |
| GGUF.tensor_count | UINT64 | 1 | `290` |
| GGUF.version | UINT32 | 1 | `3` |
| diffusion.shift_logits | BOOL | 1 | `false` |
| general.architecture | STRING | 1 | `"llada"` |
| general.basename | STRING | 1 | `"iLLaDA"` |
| general.file_type | UINT32 | 1 | `30` |
| general.finetune | STRING | 1 | `"Instruct-hf"` |
| general.license | STRING | 1 | `"apache-2.0"` |
| general.name | STRING | 1 | `"iLLaDA 8B Instruct Hf"` |
| general.quantization_version | UINT32 | 1 | `2` |
| general.size_label | STRING | 1 | `"8B"` |
| general.tags | ARRAY/STRING | 1 | `["text-generation"]` |
| general.type | STRING | 1 | `"model"` |
| llada.attention.causal | BOOL | 1 | `false` |
| llada.attention.head_count | UINT32 | 1 | `32` |
| llada.attention.head_count_kv | UINT32 | 1 | `8` |
| llada.attention.layer_norm_rms_epsilon | FLOAT32 | 1 | `9.999999747378752e-06` |
| llada.block_count | UINT32 | 1 | `32` |
| llada.context_length | UINT32 | 1 | `8192` |
| llada.embedding_length | UINT32 | 1 | `4096` |
| llada.feed_forward_length | UINT32 | 1 | `14336` |
| llada.rope.dimension_count | UINT32 | 1 | `128` |
| llada.rope.freq_base | FLOAT32 | 1 | `10000.0` |
| llada.vocab_size | UINT32 | 1 | `155136` |
| tokenizer.chat_template | STRING | 1 | `"{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{...` |
| tokenizer.ggml.add_bos_token | BOOL | 1 | `false` |
| tokenizer.ggml.add_eos_token | BOOL | 1 | `false` |
| tokenizer.ggml.bos_token_id | UINT32 | 1 | `0` |
| tokenizer.ggml.clean_spaces | BOOL | 1 | `false` |
| tokenizer.ggml.eos_token_id | UINT32 | 1 | `2` |
| tokenizer.ggml.mask_token_id | UINT32 | 1 | `5` |
| tokenizer.ggml.merges | ARRAY/STRING | 154737 | `{"kind":"array","length":154737,"sha256":"57918ad3f825683333ca7f43e16f28c283660e7dd178056cbb8837409a3802ff","preview":["Ġ Ġ","Ġ t","i n","Ġ a","e r","ï ¼","ä ¸","o n"]}` |
| tokenizer.ggml.model | STRING | 1 | `"gpt2"` |
| tokenizer.ggml.normalizer.nfc | BOOL | 1 | `true` |
| tokenizer.ggml.padding_token_id | UINT32 | 1 | `1` |
| tokenizer.ggml.pre | STRING | 1 | `"seed-coder"` |
| tokenizer.ggml.seperator_token_id | UINT32 | 1 | `6` |
| tokenizer.ggml.token_type | ARRAY/INT32 | 155136 | `{"kind":"array","length":155136,"sha256":"ae41ef86c714108104ee295eaa937551aab8425d7e60d03fa5b8af9cd7edcc83","preview":[3,3,3,3,3,3,3,3]}` |
| tokenizer.ggml.tokens | ARRAY/STRING | 155136 | `{"kind":"array","length":155136,"sha256":"9f6d306654f906efc7e4c4771889ddd2b7a68ecd2bb26d2470011edfbb961f12","preview":["<[BOS]>","<[PAD]>","<[EOS]>","<[UNK]>","<[CLS]>","<[MASK]>","<[SEP]>","<[PLHD7]>"]}` |

## Tensors

| name | type | shape | elements | bytes |
| --- | --- | --- | ---: | ---: |
| blk.0.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.0.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.0.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.0.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.0.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.0.ffn_down.weight | Q5_K | [14336, 4096] | 58720256 | 40370176 |
| blk.0.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.0.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.0.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.1.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.1.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.1.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.1.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.1.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.1.ffn_down.weight | Q5_K | [14336, 4096] | 58720256 | 40370176 |
| blk.1.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.1.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.1.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.10.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.10.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.10.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.10.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.10.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.10.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.10.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.10.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.10.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.11.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.11.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.11.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.11.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.11.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.11.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.11.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.11.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.11.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.12.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.12.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.12.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.12.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.12.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.12.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.12.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.12.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.12.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.13.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.13.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.13.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.13.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.13.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.13.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.13.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.13.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.13.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.14.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.14.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.14.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.14.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.14.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.14.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.14.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.14.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.14.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.15.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.15.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.15.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.15.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.15.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.15.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.15.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.15.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.15.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.16.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.16.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.16.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.16.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.16.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.16.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.16.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.16.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.16.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.17.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.17.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.17.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.17.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.17.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.17.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.17.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.17.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.17.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.18.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.18.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.18.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.18.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.18.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.18.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.18.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.18.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.18.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.19.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.19.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.19.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.19.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.19.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.19.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.19.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.19.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.19.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.2.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.2.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.2.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.2.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.2.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.2.ffn_down.weight | Q5_K | [14336, 4096] | 58720256 | 40370176 |
| blk.2.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.2.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.2.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.20.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.20.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.20.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.20.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.20.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.20.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.20.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.20.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.20.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.21.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.21.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.21.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.21.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.21.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.21.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.21.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.21.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.21.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.22.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.22.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.22.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.22.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.22.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.22.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.22.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.22.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.22.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.23.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.23.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.23.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.23.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.23.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.23.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.23.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.23.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.23.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.24.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.24.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.24.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.24.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.24.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.24.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.24.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.24.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.24.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.25.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.25.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.25.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.25.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.25.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.25.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.25.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.25.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.25.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.26.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.26.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.26.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.26.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.26.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.26.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.26.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.26.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.26.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.27.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.27.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.27.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.27.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.27.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.27.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.27.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.27.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.27.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.28.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.28.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.28.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.28.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.28.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.28.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.28.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.28.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.28.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.29.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.29.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.29.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.29.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.29.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.29.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.29.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.29.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.29.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.3.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.3.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.3.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.3.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.3.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.3.ffn_down.weight | Q5_K | [14336, 4096] | 58720256 | 40370176 |
| blk.3.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.3.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.3.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.30.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.30.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.30.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.30.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.30.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.30.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.30.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.30.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.30.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.31.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.31.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.31.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.31.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.31.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.31.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.31.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.31.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.31.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.4.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.4.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.4.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.4.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.4.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.4.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.4.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.4.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.4.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.5.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.5.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.5.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.5.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.5.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.5.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.5.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.5.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.5.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.6.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.6.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.6.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.6.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.6.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.6.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.6.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.6.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.6.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.7.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.7.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.7.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.7.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.7.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.7.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.7.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.7.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.7.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.8.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.8.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.8.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.8.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.8.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.8.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.8.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.8.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.8.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.9.attn_k.weight | IQ4_XS | [4096, 1024] | 4194304 | 2228224 |
| blk.9.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.9.attn_output.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.9.attn_q.weight | IQ4_XS | [4096, 4096] | 16777216 | 8912896 |
| blk.9.attn_v.weight | Q5_K | [4096, 1024] | 4194304 | 2883584 |
| blk.9.ffn_down.weight | IQ4_XS | [14336, 4096] | 58720256 | 31195136 |
| blk.9.ffn_gate.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| blk.9.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.9.ffn_up.weight | IQ4_XS | [4096, 14336] | 58720256 | 31195136 |
| output_norm.weight | F32 | [4096] | 4096 | 16384 |
| token_embd.weight | Q6_K | [4096, 155136] | 635437056 | 521256960 |
