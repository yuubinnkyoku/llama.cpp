# W0 op mapping and HTP status

Source for the HTP column: `ggml/src/ggml-hexagon/ggml-hexagon.cpp`
(`op_remap_to_htp` around line 7807, `ggml_backend_hexagon_device_supports_op` around
line 8907, and the per-op support predicates). Source for the reference ops: the
open_oasis_master files listed in `01-architecture.md`.

## DiT ops

| reference op | where | ggml op | HTP kernel | constraint that matters here |
|---|---|---|---|---|
| Conv2d 2x2 stride 2 (patch embed) | `dit.PatchEmbed` | reshape + `ggml_mul_mat` (no im2col needed) | MUL_MAT F16 | src0 F16, src1 F16/F32, dst F32 |
| Linear / to_qkv / to_out / MLP / predictor | everywhere | `ggml_mul_mat` | MUL_MAT F16 | batched src1 allowed when ne[2], ne[3] are multiples of the weight's |
| LayerNorm, no affine | `dit` blocks, `FinalLayer` | `ggml_norm` | NORM | f32 in/out |
| LayerNorm, affine | VAE blocks | `ggml_norm` + `ggml_mul` + `ggml_add` | NORM, MUL, ADD | |
| SiLU (adaLN input) | `dit` blocks | `ggml_silu` | UNARY_SILU | |
| GELU tanh approximation | DiT MLP | `ggml_gelu` | UNARY_GELU | exact match to `nn.GELU(approximate="tanh")` |
| GELU erf | VAE MLP | `ggml_gelu_erf` | UNARY_GELU_ERF | |
| adaLN modulate `x*(1+s)+sh` | `dit.modulate` | `ggml_add` + `ggml_mul` (+ broadcast) | ADD, MUL | shift/scale are per frame, broadcast over tokens |
| gate `g*x` | `dit.gate` | `ggml_mul` | MUL | |
| residual add | `dit` blocks | `ggml_add` | ADD | |
| temporal rotary | `TemporalAxialAttention` | `ggml_rope_ext` NORM mode, n_dims 64, theta 10000 | ROPE | positions restart at 0 per window |
| spatial rotary (pixel, axial) | `SpatialAxialAttention` | compose: view even/odd + mul/add + concat | MUL, ADD, CONCAT, VIEW | no single ggml op; table is constant per grid |
| attention (spatial, 144 tokens) | `SpatialAxialAttention` | `ggml_flash_attn_ext` | FLASH_ATTN_EXT | **dst ne[3] must be 1**; here batch = T frames, so it does not fit |
| attention (temporal, T tokens, causal) | `TemporalAxialAttention` | `ggml_flash_attn_ext` + F16 causal mask | FLASH_ATTN_EXT | **dst ne[3] must be 1**; here batch = 144 positions |
| attention fallback | both | `mul_mat` + `softmax` + `mul_mat` | MUL_MAT, SOFTMAX | works with batch, costs more memory |
| unpatchify 6D permute | `dit.DiT.unpatchify` | reshape + permute + `cont` | CPY/CONT | host-side layout only |
| timestep embedding (sin/cos) | `dit.TimestepEmbedder` | precomputed on host per t value, or `rope`-like tables | n/a | 256 features, 2 matmuls |

## VAE ops

Same primitives plus:

| reference op | ggml op | HTP kernel | note |
|---|---|---|---|
| patchify (patch 20, stride 20) | reshape + `ggml_mul_mat` (1200 -> 1024) | MUL_MAT | non-overlapping, so no im2col |
| qkv with bias, proj with bias | `mul_mat` + `add` | MUL_MAT, ADD | bias present, unlike DiT attention |
| `quant_conv` 1024 -> 32, mean/logvar split | `mul_mat` + view | MUL_MAT | inference uses mean only |
| `post_quant_conv` 16 -> 1024 | `mul_mat` | MUL_MAT | |
| `predictor` 1024 -> 1200 | `mul_mat` | MUL_MAT | |
| unpatchify to 3x360x640 | reshape/permute/cont | CONT | |
| axial pixel rotary over 18x32 | compose, 32 of 64 dims | MUL, ADD, CONCAT | |

## ggml ops that do not exist

None of the reference ops lacks a ggml equivalent. The gaps are compositional:

1. Pixel-axial rotary with linear frequencies. ggml `rope` assumes geometric theta and one
   position axis. The spatial table is constant for the 9x16 grid, so it can be built on the
   host once and applied as four elementwise ops plus a concat per tensor. 9 nodes per
   rotated tensor.
2. 6D unpatchify. ggml is 4D. Express as reshape 144 x (2,2,16) -> permute -> cont.
3. Fused adaLN. Compose add/mul; the modulation matmul is per frame, not per token.
4. Causal mask for temporal FA must be a materialised F16 tensor (T x T), since the HTP path
   takes a mask rather than a causal flag.

## HTP FA limitation (the one real blocker for attention offload)

`ggml_backend_hexagon_device_supports_op` rejects `GGML_OP_FLASH_ATTN_EXT` when
`dst->ne[3] != 1`, and `ggml_hexagon_supported_flash_attn_ext` additionally requires
q in F16/F32, k and v in F16 or Q8_0, mask F16. Both axial attentions here have a batch
dimension of 32 and 144 respectively, so the current HVX/HMX path cannot take them as one
op. Options, in the order they should be measured:

1. Decompose attention into `mul_mat` (QK^T, batched), `softmax`, `mul_mat` (PV, batched).
   All three are HTP-supported with batching. This is the only option that keeps a whole
   DiT step inside one HTP graph.
2. Loop over the batch on the host: 32 FA launches per spatial attention per block per step
   (512 per step) and 144 per temporal attention. This multiplies split boundaries by
   about 50 and is a poor fit for a 99-step loop.
3. Keep attention on the CPU and offload only matmuls. This is the Phase 3 bring-up path,
   not the end state, because the CPU then also has to do every elementwise op between the
   matmuls.

## Node census per DiT step (derived, for split accounting)

- matmuls: 10 per block x 16 + timestep MLP 2 + final layer 2 + patch embed 1 = 165.
- elementwise and layout ops: about 50 per block x 16 plus the final layer, i.e. roughly
  850 to 1000 small ops over 4608 x 1024 tensors at T = 32.
- A whole-rollout count: 31 frames x 100 steps x 165 matmuls = 511,500 matmuls per rollout,
  16,335 per steady-state frame.

## Existing runtime gates to reuse

The fork already exposes op selection through `GGML_HEXAGON_*`: `OPFILTER`, `MM_SELECT`,
`NHMX`, `NHVX`, `FA_SELECT`, `FFN_OFFLOAD`, `OPFUSION`, `OPTRACE`, `PROFILE`, `TIMELINE`.
Model-level gates such as `GGML_OASIS_HTP_MM=1` should sit on top of these rather than add
another op-selection mechanism: the architecture gate decides which tensors are candidates,
and the existing hexagon gates decide how each op runs.
