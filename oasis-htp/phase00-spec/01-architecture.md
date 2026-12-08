# W0 architecture spec

Status: complete for the code-level facts. Weight-level facts (tensor names, exact
checkpoint contents) are NOT_VERIFIED because the gated checkpoint is not on this host.

## Source provenance

The public `etched-ai/open-oasis` repository returns 404. The MIT-licensed reference
implementation is embedded in the Hugging Face Space `tree3po/oasis-game` under
`open_oasis_master/`. Files fetched 2026-12-08:

| file | sha256 |
|---|---|
| `dit.py` | 9cbba4db2b7ac00cb500aa1c6fcb01a8be2de09341c7da0233f9e394b9032145 |
| `vae.py` | ee401d14a59ca2c02357522ef175bd7c7d98b0c4de92207e7fc59efa5f44fb7c |
| `attention.py` | a3fb051dc60ab195fdc7b7269953916402183bea3ea16be4346f04dbbe3c6644 |
| `embeddings.py` | c52f696f092d01f700a8e78b0a0e114b16750af3b1c57f18c1a75d41aeedde96 |
| `generate.py` | 7fb35b4e488e2e35a1717a45687758494548054462423b57035adc785e892cb0 |
| `utils.py` | 41717fd227108be5aee677a29f4e74b9cf07d6c57ec8d7037a7d97de12c9476a |
| `rotary_embedding_torch.py` | 49681429ffb16bc2082474672c049528b165088068c7b93a1acf61b0d82a0fc0 |
| `LICENSE` | a677a3b16635512bc1dcbe0502ac8555702c7f4e3247ca6a94b8b83332f8ba9a |

License is MIT, `Copyright (c) 2024 Etched & Decart`. The weights repository metadata
declares `license: mit` and `gated: auto`. Commercial terms still need the owner's
confirmation because the gated card cannot be read from this host.

## Parameter counts (MEASURED, random init, torch 2.15.0+cpu)

| module | params |
|---|---:|
| DiT-S/2 | 607,943,792 |
| ViT-L/20 shallow-encoder VAE | 229,246,160 |
| total | 837,189,952 |

fp16 weight footprint is 1.559 GiB. The "500M" name understates the DiT by 22%.

## DiT

- Input latent: 16 channels x 18 x 32 (H x W). Source: 360x640 pixels, VAE patch 20.
- Patch embed: Conv2d(3 -> 1024 is VAE; DiT is 16 -> 1024), kernel 2 x 2, stride 2, bias,
  144 tokens per frame on a 9 x 16 grid.
- Width 1024, depth 16, 16 heads x 64, MLP ratio 4 (4096), GELU tanh approximation.
- Two axial attentions per block, both residual, both with adaLN modulation:
  - spatial: within one frame, 144 tokens, not causal, 16 heads, rotary applied to q and k.
  - temporal: across frames for each spatial position, causal, 16 heads, 1D rotary.
- No qkv bias (`to_qkv` bias=False), `to_out` has bias. LayerNorm has no affine
  (elementwise_affine=False, eps 1e-6).
- adaLN: per block, `SiLU(c) -> Linear(1024, 6144)` -> chunk 6. Separate modulation for the
  spatial and the temporal half, so 2 x 6144 per block.
- Final layer: non-affine LayerNorm, `SiLU(c) -> Linear(1024, 2048)` -> shift/scale,
  then `Linear(1024, 64)` for 2x2x16 patch values.

### Conditioning

- Timestep: per frame. `TimestepEmbedder` maps scalar t through 256 sinusoidal features,
  then `Linear(256,1024) -> SiLU -> Linear(1024,1024)`.
- Action: `Linear(25,1024)` added to the timestep embedding before the blocks.
- 25 action dims (`utils.py::ACTION_KEYS`): inventory, ESC, hotbar.1-9, forward, back,
  left, right, cameraX, cameraY, jump, sneak, sprint, swapHands, attack, use, pickItem, drop.
  Keys are 0/1. Camera values are integers 0..80, mapped to [-1, 1] by `(v - 40) / 40`;
  the sample data confirms 0..79 in practice. The vendor sample file
  `snippy-...actions.pt` holds 1200 entries of 24 keys plus a 2-element camera array, and
  every key is strictly 0 or 1 (checked).
- Because t and c are per frame, every frame of the window has its own modulation. The two
  context and target frames in one step can carry different noise levels.

### Rotary

- Spatial (`dit.py::DiT.spatial_rotary_emb`): `RotaryEmbedding(dim=32, freqs_for="pixel",
  max_freq=256)`. Frequencies are `linspace(1, 128, 16) * pi`, not the geometric language
  schedule. Axial over the 9 x 16 grid: positions are `linspace(-1, 1, steps=dim)` per axis,
  32 rotated dims per axis, 64 total, so the rotation covers the whole head.
- Temporal (`dit.py::DiT.temporal_rotary_emb`): `RotaryEmbedding(dim=64)`, default `lang`
  schedule with theta 10000, positions 0..T-1, adjacent element pairs (GPT-J style).
  Applied with `seq_dim=-2` after the head/position rearrange.
- VAE attention rotary (`vae.py::Attention`): `dim=head_dim//4=16`, `pixel`, `max_freq=576`.
  Axial over the 18 x 32 token grid, 16 rotated dims per axis, 32 total, applied to the first
  32 of the 64 head dims.

## Denoise loop (the actual sampling algorithm)

From `generate.py` lines 33-118:

- `total_frames = 32`, `n_prompt_frames = 1`, `ddim_noise_steps = 100`.
- `noise_range = linspace(-1, 999, 101)`, so `noise_range[j] = 10*j - 1`.
- `noise_abs_max = 20` clamps every Gaussian.
- `ctx_max_noise_idx = 30`, so the context sits at t = 299 until the target frame reaches it.
- Per generated frame i = 1..31:
  - draw one noise tensor for the new frame, clamp to +-20, append it to x.
  - window start is `max(0, i + 1 - 32)`, so the window grows to 32 frames and then slides.
  - 100 steps, `noise_idx` from 100 down to 1:
    - `t_ctx = noise_range[min(noise_idx, 30)]`, target `t = noise_range[noise_idx]`.
    - re-noise every context frame from its stored clean value with fresh noise at `t_ctx`.
    - one DiT forward on the whole window; only the last frame's prediction is used.
    - v-prediction DDIM update: `x_start = sqrt(ac)*x - sqrt(1-ac)*v`,
      `x_noise = (x/sqrt(ac) - x_start) / sqrt(1/ac - 1)`,
      `x_pred = sqrt(ac_next)*x_start + x_noise*sqrt(1-ac_next)`; store only the last frame.
- `sigmoid_beta_schedule(1000)`: beta[0] = 3.0e-4, beta[999] = 0.999, ac[999] = 0
  (sqrt = 5.0e-4), ac[299] = 0.7967, ac[9] = 0.99692, ac[0] = 0.99970.
- The last step is algebraically a no-op: at `noise_idx = 1` we get `t = 9` and
  `t_next = noise_range[0] = -1`, which is clamped to `t`, so `x_pred == x`. The stored
  frame effectively stops at t = 9. 99 of the 100 forwards change state.
- Denoise forwards per generated frame: 100. Per 32-frame rollout: 31 x 100 = 3100.
  Window length grows 2 -> 32, so the token count per forward is 144*T.
- Noise is stochastic per step (fresh context noise), so exact parity requires sharing the
  noise stream, not just the seed of a foreign RNG. See `03-graph-design.md`.

## ViT VAE

- Input 3 x 360 x 640, patch 20, non-overlapping, so patchify is a reshape plus one matmul
  against a 1200 x 1024 matrix. No overlapping im2col is needed.
- Encoder: 6 blocks, width 1024, 16 heads, MLP 4096, GELU erf (exact, not tanh),
  full attention over 576 tokens, no causal mask. qkv and proj have bias.
- Bottleneck: `quant_conv: Linear(1024, 32)`, split into mean and logvar (clamped -30..20).
  Inference uses the mean only, times `scaling_factor = 0.07843137255`.
- Decoder: `post_quant_conv: Linear(16, 1024)`, 12 blocks, `dec_norm`, then
  `predictor: Linear(1024, 1200)`, unpatchify to 3 x 360 x 640. Output `(z + 1) / 2`.
- Module census: Conv2d appears once (patch embed). Linear 75, LayerNorm 38, Mlp 18.
  There is no conv decoder stack and no unshuffle or resize op anywhere.

## FLOPs (MEASURED with torch.utils.flop_counter.FlopCounterMode)

- DiT: 818,111,730 FLOP per token (including per-frame adaLN amortised over 576 tokens).
  T = 4 (576 tokens): 471 GFLOP. T = 32 (4608 tokens): 3.77 TFLOP.
- VAE encode + decode of one frame: 288 GFLOP (decoder is roughly two thirds).
- Attention share at T = 32 is about 1.4% of DiT FLOPs (spatial 43 GFLOP, temporal 10 GFLOP,
  against 3.77 TFLOP of token-linear work). Token-linear matmuls are the whole cost.

## Corrections to the plan document's assumptions

1. 1 frame is 100 denoise forwards, not a small constant. The 32-frame rollout is
   6.2 PFLOP, not hundreds of GFLOP.
2. The VAE is not a conv-heavy decoder. It is 12 ViT blocks at 576 tokens plus one patch
   matmul. Offloading it to Vulkan is not the obvious move. Its whole per-frame cost is
   288 GFLOP, about 0.08% of the steady-state DiT per-frame cost.
3. The window length T varies from 2 to 32 across a rollout, so the graph shape changes per
   frame unless padded. Noise level and actions are already tensors, so they do not force a
   rebuild.
4. Weights are 1.56 GiB fp16 and are re-read on every one of the 99 effective steps,
   i.e. 154 GiB per steady-state frame. Bandwidth matters as much as TOPS.
