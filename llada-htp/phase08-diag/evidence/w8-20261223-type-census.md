# W8 iLLaDA IQ4_XS GGUF tensor type census

- model: `D:\llada-w0\out\w4_quants\iLLaDA-8B-Instruct-IQ4_XS-run1.gguf`
- SHA256: `c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346`
- bytes: 4294016512
- tensors: **290**
- counts: **{'F32': 65, 'Q6_K': 1, 'IQ4_XS': 188, 'Q5_K': 36}**
- matmul weights: **225**; HMX tiled type/shape candidates: **225**; outside: **0**

## by type

| type | count | tiled type | matmul_check_types | repack switch | row layout |
| --- | ---: | :---: | :---: | :---: | --- |
| F32 | 65 | True | True | True | repack_float_to_f16_tiled<float>; 2 B/element f16 tile payload |
| IQ4_XS | 188 | True | True | True | repack_iq4_xs_tiled; IQ4_NL tile layout; HTP_TENSOR_TILE_SIZE_IQ4_NL=576 B/tile |
| Q5_K | 36 | True | True | True | repack_q5_K_tiled; HTP_TENSOR_TILE_SIZE_Q5_K=768 B/tile |
| Q6_K | 1 | True | True | True | repack_q6_K_tiled; HTP_TENSOR_TILE_SIZE_Q6_K=896 B/tile |

## by role

```
{'norm_weight': 65, 'matmul_weight_tied_token_embd': 1, 'matmul_weight': 224}
```

All 225 MUL_MAT weights are IQ4_XS/Q5_K/Q6_K and pass the tiled type and shape preconditions. The 65 F32 tensors are output_norm and block attn_norm/ffn_norm (not MUL_MAT operands). `token_embd.weight` (Q6_K) is tied as the output projection; the 32 block attn_v and the first four ffn_down are Q5_K, not IQ4_XS.

## all 290 tensors

| # | name | type | shape | nbytes | role | tiled candidate |
| ---: | --- | --- | --- | ---: | --- | :---: |
| 1 | output_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 2 | token_embd.weight | Q6_K | [4096, 155136] | 521256960 | matmul_weight_tied_token_embd | True |
| 3 | blk.0.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 4 | blk.0.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 5 | blk.0.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 6 | blk.0.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 7 | blk.0.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 8 | blk.0.ffn_down.weight | Q5_K | [14336, 4096] | 40370176 | matmul_weight | True |
| 9 | blk.0.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 10 | blk.0.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 11 | blk.0.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 12 | blk.1.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 13 | blk.1.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 14 | blk.1.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 15 | blk.1.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 16 | blk.1.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 17 | blk.1.ffn_down.weight | Q5_K | [14336, 4096] | 40370176 | matmul_weight | True |
| 18 | blk.1.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 19 | blk.1.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 20 | blk.1.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 21 | blk.2.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 22 | blk.2.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 23 | blk.2.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 24 | blk.2.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 25 | blk.2.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 26 | blk.2.ffn_down.weight | Q5_K | [14336, 4096] | 40370176 | matmul_weight | True |
| 27 | blk.2.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 28 | blk.2.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 29 | blk.2.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 30 | blk.3.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 31 | blk.3.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 32 | blk.3.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 33 | blk.3.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 34 | blk.3.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 35 | blk.3.ffn_down.weight | Q5_K | [14336, 4096] | 40370176 | matmul_weight | True |
| 36 | blk.3.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 37 | blk.3.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 38 | blk.3.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 39 | blk.4.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 40 | blk.4.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 41 | blk.4.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 42 | blk.4.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 43 | blk.4.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 44 | blk.4.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 45 | blk.4.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 46 | blk.4.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 47 | blk.4.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 48 | blk.5.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 49 | blk.5.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 50 | blk.5.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 51 | blk.5.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 52 | blk.5.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 53 | blk.5.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 54 | blk.5.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 55 | blk.5.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 56 | blk.5.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 57 | blk.6.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 58 | blk.6.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 59 | blk.6.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 60 | blk.6.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 61 | blk.6.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 62 | blk.6.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 63 | blk.6.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 64 | blk.6.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 65 | blk.6.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 66 | blk.7.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 67 | blk.7.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 68 | blk.7.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 69 | blk.7.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 70 | blk.7.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 71 | blk.7.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 72 | blk.7.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 73 | blk.7.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 74 | blk.7.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 75 | blk.8.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 76 | blk.8.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 77 | blk.8.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 78 | blk.8.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 79 | blk.8.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 80 | blk.8.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 81 | blk.8.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 82 | blk.8.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 83 | blk.8.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 84 | blk.9.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 85 | blk.9.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 86 | blk.9.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 87 | blk.9.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 88 | blk.9.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 89 | blk.9.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 90 | blk.9.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 91 | blk.9.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 92 | blk.9.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 93 | blk.10.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 94 | blk.10.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 95 | blk.10.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 96 | blk.10.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 97 | blk.10.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 98 | blk.10.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 99 | blk.10.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 100 | blk.10.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 101 | blk.10.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 102 | blk.11.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 103 | blk.11.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 104 | blk.11.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 105 | blk.11.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 106 | blk.11.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 107 | blk.11.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 108 | blk.11.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 109 | blk.11.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 110 | blk.11.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 111 | blk.12.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 112 | blk.12.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 113 | blk.12.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 114 | blk.12.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 115 | blk.12.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 116 | blk.12.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 117 | blk.12.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 118 | blk.12.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 119 | blk.12.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 120 | blk.13.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 121 | blk.13.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 122 | blk.13.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 123 | blk.13.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 124 | blk.13.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 125 | blk.13.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 126 | blk.13.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 127 | blk.13.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 128 | blk.13.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 129 | blk.14.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 130 | blk.14.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 131 | blk.14.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 132 | blk.14.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 133 | blk.14.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 134 | blk.14.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 135 | blk.14.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 136 | blk.14.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 137 | blk.14.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 138 | blk.15.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 139 | blk.15.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 140 | blk.15.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 141 | blk.15.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 142 | blk.15.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 143 | blk.15.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 144 | blk.15.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 145 | blk.15.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 146 | blk.15.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 147 | blk.16.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 148 | blk.16.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 149 | blk.16.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 150 | blk.16.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 151 | blk.16.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 152 | blk.16.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 153 | blk.16.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 154 | blk.16.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 155 | blk.16.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 156 | blk.17.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 157 | blk.17.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 158 | blk.17.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 159 | blk.17.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 160 | blk.17.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 161 | blk.17.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 162 | blk.17.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 163 | blk.17.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 164 | blk.17.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 165 | blk.18.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 166 | blk.18.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 167 | blk.18.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 168 | blk.18.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 169 | blk.18.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 170 | blk.18.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 171 | blk.18.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 172 | blk.18.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 173 | blk.18.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 174 | blk.19.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 175 | blk.19.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 176 | blk.19.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 177 | blk.19.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 178 | blk.19.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 179 | blk.19.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 180 | blk.19.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 181 | blk.19.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 182 | blk.19.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 183 | blk.20.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 184 | blk.20.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 185 | blk.20.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 186 | blk.20.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 187 | blk.20.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 188 | blk.20.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 189 | blk.20.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 190 | blk.20.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 191 | blk.20.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 192 | blk.21.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 193 | blk.21.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 194 | blk.21.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 195 | blk.21.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 196 | blk.21.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 197 | blk.21.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 198 | blk.21.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 199 | blk.21.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 200 | blk.21.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 201 | blk.22.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 202 | blk.22.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 203 | blk.22.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 204 | blk.22.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 205 | blk.22.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 206 | blk.22.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 207 | blk.22.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 208 | blk.22.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 209 | blk.22.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 210 | blk.23.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 211 | blk.23.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 212 | blk.23.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 213 | blk.23.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 214 | blk.23.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 215 | blk.23.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 216 | blk.23.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 217 | blk.23.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 218 | blk.23.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 219 | blk.24.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 220 | blk.24.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 221 | blk.24.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 222 | blk.24.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 223 | blk.24.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 224 | blk.24.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 225 | blk.24.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 226 | blk.24.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 227 | blk.24.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 228 | blk.25.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 229 | blk.25.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 230 | blk.25.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 231 | blk.25.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 232 | blk.25.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 233 | blk.25.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 234 | blk.25.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 235 | blk.25.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 236 | blk.25.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 237 | blk.26.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 238 | blk.26.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 239 | blk.26.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 240 | blk.26.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 241 | blk.26.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 242 | blk.26.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 243 | blk.26.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 244 | blk.26.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 245 | blk.26.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 246 | blk.27.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 247 | blk.27.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 248 | blk.27.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 249 | blk.27.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 250 | blk.27.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 251 | blk.27.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 252 | blk.27.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 253 | blk.27.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 254 | blk.27.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 255 | blk.28.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 256 | blk.28.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 257 | blk.28.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 258 | blk.28.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 259 | blk.28.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 260 | blk.28.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 261 | blk.28.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 262 | blk.28.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 263 | blk.28.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 264 | blk.29.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 265 | blk.29.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 266 | blk.29.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 267 | blk.29.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 268 | blk.29.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 269 | blk.29.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 270 | blk.29.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 271 | blk.29.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 272 | blk.29.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 273 | blk.30.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 274 | blk.30.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 275 | blk.30.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 276 | blk.30.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 277 | blk.30.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 278 | blk.30.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 279 | blk.30.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 280 | blk.30.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 281 | blk.30.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 282 | blk.31.attn_k.weight | IQ4_XS | [4096, 1024] | 2228224 | matmul_weight | True |
| 283 | blk.31.attn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 284 | blk.31.attn_output.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 285 | blk.31.attn_q.weight | IQ4_XS | [4096, 4096] | 8912896 | matmul_weight | True |
| 286 | blk.31.attn_v.weight | Q5_K | [4096, 1024] | 2883584 | matmul_weight | True |
| 287 | blk.31.ffn_down.weight | IQ4_XS | [14336, 4096] | 31195136 | matmul_weight | True |
| 288 | blk.31.ffn_gate.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
| 289 | blk.31.ffn_norm.weight | F32 | [4096] | 16384 | norm_weight | False |
| 290 | blk.31.ffn_up.weight | IQ4_XS | [4096, 14336] | 31195136 | matmul_weight | True |
