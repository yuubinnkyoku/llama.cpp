# GGUF arch facts: llada-8b.gguf

- path: `D:\llada-w0\models\llada-8b-gguf\llada-8b.gguf`
- size: 16036870944 bytes
- sha256: `7d44e25ddc6432dde4890776a2c4381650f131e9de719e85d9b673170f1689ca`
- gguf_version: 3
- tensors: 291 (F16=226, F32=65)
- metadata keys: 35

## Metadata

| key | type | count | value |
| --- | --- | ---: | --- |
| GGUF.kv_count | UINT64 | 1 | `32` |
| GGUF.tensor_count | UINT64 | 1 | `291` |
| GGUF.version | UINT32 | 1 | `3` |
| diffusion.shift_logits | UINT32 | 1 | `0` |
| general.architecture | STRING | 1 | `"llada"` |
| general.basename | STRING | 1 | `"llada"` |
| general.file_type | UINT32 | 1 | `1` |
| general.license | STRING | 1 | `"mit"` |
| general.name | STRING | 1 | `"Llada 8b"` |
| general.quantization_version | UINT32 | 1 | `2` |
| general.size_label | STRING | 1 | `"8B"` |
| general.tags | ARRAY/STRING | 1 | `["text-generation"]` |
| general.type | STRING | 1 | `"model"` |
| llada.attention.causal | BOOL | 1 | `false` |
| llada.attention.head_count | UINT32 | 1 | `32` |
| llada.attention.layer_norm_rms_epsilon | FLOAT32 | 1 | `9.999999747378752e-06` |
| llada.block_count | UINT32 | 1 | `32` |
| llada.context_length | UINT32 | 1 | `4096` |
| llada.embedding_length | UINT32 | 1 | `4096` |
| llada.feed_forward_length | UINT32 | 1 | `12288` |
| llada.rope.dimension_count | UINT32 | 1 | `128` |
| llada.rope.freq_base | FLOAT32 | 1 | `500000.0` |
| llada.vocab_size | UINT32 | 1 | `126464` |
| tokenizer.chat_template | STRING | 1 | `"{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = '<\|start_header_id\|>' + message['role'] + '<\|end_header_id\|>\n\n'+ message['content'] \| trim + '<\|eot_id\|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}{{ content }}{% end...` |
| tokenizer.ggml.add_bos_token | BOOL | 1 | `true` |
| tokenizer.ggml.add_eos_token | BOOL | 1 | `false` |
| tokenizer.ggml.bos_token_id | UINT32 | 1 | `126080` |
| tokenizer.ggml.eos_token_id | UINT32 | 1 | `126081` |
| tokenizer.ggml.mask_token_id | UINT32 | 1 | `126336` |
| tokenizer.ggml.merges | ARRAY/STRING | 125824 | `{"kind":"array","length":125824,"sha256":"1bf7d93563230b18ea3d96ce5919ada0b7a43d21ef7e0b7091ecc3d2df03c4bf","preview":["Ġ Ġ","Ġ t","i n","Ġ a","h e","r e","o n","ĠĠ ĠĠ"]}` |
| tokenizer.ggml.model | STRING | 1 | `"gpt2"` |
| tokenizer.ggml.padding_token_id | UINT32 | 1 | `126081` |
| tokenizer.ggml.pre | STRING | 1 | `"bailingmoe"` |
| tokenizer.ggml.token_type | ARRAY/INT32 | 126464 | `{"kind":"array","length":126464,"sha256":"e547ebe28324118550066c109c22604a484bd2b447ff5817670846eabdab0842","preview":[1,1,1,1,1,1,1,1]}` |
| tokenizer.ggml.tokens | ARRAY/STRING | 126464 | `{"kind":"array","length":126464,"sha256":"5cb797b89454c3325e26da875b3b46212147805b4dfda97b65c9078cf9a5502a","preview":["!","\"","#","$","%","&","'","("]}` |

## Tensors

| name | type | shape | elements | bytes |
| --- | --- | --- | ---: | ---: |
| blk.0.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.0.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.0.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.0.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.0.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.0.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.0.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.0.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.0.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.1.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.1.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.1.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.1.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.1.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.1.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.1.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.1.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.1.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.10.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.10.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.10.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.10.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.10.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.10.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.10.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.10.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.10.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.11.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.11.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.11.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.11.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.11.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.11.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.11.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.11.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.11.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.12.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.12.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.12.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.12.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.12.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.12.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.12.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.12.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.12.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.13.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.13.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.13.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.13.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.13.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.13.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.13.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.13.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.13.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.14.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.14.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.14.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.14.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.14.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.14.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.14.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.14.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.14.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.15.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.15.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.15.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.15.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.15.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.15.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.15.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.15.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.15.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.16.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.16.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.16.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.16.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.16.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.16.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.16.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.16.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.16.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.17.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.17.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.17.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.17.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.17.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.17.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.17.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.17.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.17.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.18.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.18.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.18.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.18.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.18.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.18.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.18.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.18.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.18.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.19.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.19.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.19.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.19.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.19.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.19.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.19.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.19.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.19.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.2.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.2.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.2.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.2.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.2.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.2.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.2.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.2.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.2.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.20.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.20.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.20.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.20.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.20.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.20.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.20.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.20.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.20.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.21.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.21.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.21.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.21.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.21.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.21.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.21.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.21.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.21.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.22.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.22.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.22.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.22.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.22.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.22.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.22.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.22.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.22.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.23.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.23.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.23.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.23.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.23.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.23.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.23.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.23.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.23.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.24.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.24.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.24.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.24.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.24.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.24.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.24.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.24.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.24.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.25.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.25.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.25.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.25.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.25.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.25.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.25.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.25.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.25.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.26.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.26.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.26.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.26.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.26.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.26.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.26.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.26.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.26.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.27.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.27.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.27.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.27.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.27.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.27.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.27.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.27.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.27.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.28.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.28.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.28.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.28.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.28.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.28.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.28.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.28.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.28.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.29.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.29.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.29.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.29.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.29.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.29.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.29.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.29.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.29.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.3.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.3.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.3.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.3.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.3.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.3.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.3.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.3.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.3.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.30.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.30.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.30.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.30.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.30.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.30.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.30.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.30.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.30.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.31.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.31.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.31.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.31.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.31.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.31.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.31.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.31.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.31.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.4.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.4.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.4.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.4.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.4.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.4.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.4.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.4.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.4.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.5.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.5.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.5.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.5.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.5.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.5.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.5.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.5.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.5.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.6.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.6.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.6.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.6.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.6.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.6.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.6.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.6.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.6.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.7.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.7.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.7.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.7.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.7.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.7.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.7.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.7.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.7.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.8.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.8.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.8.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.8.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.8.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.8.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.8.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.8.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.8.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.9.attn_k.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.9.attn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.9.attn_output.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.9.attn_q.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.9.attn_v.weight | F16 | [4096, 4096] | 16777216 | 33554432 |
| blk.9.ffn_down.weight | F16 | [12288, 4096] | 50331648 | 100663296 |
| blk.9.ffn_gate.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| blk.9.ffn_norm.weight | F32 | [4096] | 4096 | 16384 |
| blk.9.ffn_up.weight | F16 | [4096, 12288] | 50331648 | 100663296 |
| output.weight | F16 | [4096, 126464] | 517996544 | 1035993088 |
| output_norm.weight | F32 | [4096] | 4096 | 16384 |
| token_embd.weight | F16 | [4096, 126464] | 517996544 | 1035993088 |
