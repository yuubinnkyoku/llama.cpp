# W0 graph design decisions

Each decision records the alternatives and the reason. These are decisions for the Phase 1
graph builder; none of them is implemented yet.

## D1. Static graph per window length, noise and action as tensors

Decision: build one ggml graph per window length T (2..32), reuse it for all 99 denoise
steps of that frame. `t` (float, per frame), actions (25 per frame) and the latent window
are graph inputs. No graph rebuild per step.

Why: the reference already passes t and actions as tensors, and the adaLN path is
`SiLU(c) -> Linear` on those tensors, so nothing depends on the noise value at graph build
time. The only shape that changes during a rollout is T.

Alternatives rejected:

- Pad every step to 32 frames and rely on causal masking. Exact (see D2) but costs
  sum(T=2..32)/32 = 1.9x the FLOPs of the whole rollout.
- Rebuild the graph for every step. Correct but pointless: T is constant within a frame.

Measured support: graph build cost is not measured yet; Phase 2 will compare 31 builds per
rollout against the 99-step reuse. Expectation is that neither build nor allocation is
visible next to 100 forwards.

## D2. Padding is exact without a mask, but still rejected

Because temporal attention is causal, appending frames at the end cannot change earlier
frames' outputs, so a zero-padded window produces bit-identical results for the real frames
with no mask at all. This makes padding a valid fallback if a varying T ever causes trouble
on HTP. It is rejected as the default only because of the 1.9x FLOP cost.

## D3. Canonical latent layout is channels-first, one shuffle per forward

The denoiser state, the DDIM update, the VAE input and the final frame all use
`(16, 18, 32, T)`. The patch layout `(144, 64, T)` is produced at the start of each forward
by one `permute + cont` and consumed by the final layer, which unshuffles back inside the
graph. The host never handles patch layout.

Cost of the shuffle: 18.9 MB at T = 32, once per forward.

## D4. Noise source is a counter-based generator, mirrored on the host and in the port

The reference draws two kinds of Gaussian per step: one chunk noise when a frame is
appended, and one context noise per denoise step. Exact parity needs identical noise on
both sides, and dumping them is 1.5 GB per rollout (3069 tensors of 590 KB).

Decision: replace `torch.randn` with a small explicit generator, splitmix64 into Box-Muller,
one seed per (frame, step, kind), implemented identically in Python and C++ (about 20 lines
each). The reference harness writes the used seeds into its manifest. The original
`torch.randn` path stays available behind a flag for reproducing the vendor script.

## D5. Rope: spatial as constant tables, temporal as ggml_rope

- Temporal: `ggml_rope_ext` with NORM mode (adjacent pairs), n_dims 64, theta 10000,
  positions 0..T-1 per window. This matches `rotate_queries_or_keys` with the default `lang`
  schedule and the adjacent-pair `rotate_half`. Sign convention still needs a one-layer
  fixture against the reference in Phase 1.
- Spatial: no single ggml op. Build cos/sin tables for the 9x16 grid once (constant, per
  axis 32 dims). Apply with even/odd views, four muls, two adds and one concat per tensor.
  The dot product is invariant to a permutation applied to both q and k, so q and k may stay
  in a pair-major layout as long as v is untouched.

## D6. Attention on HTP: decompose to batched matmul, not FA

The fork's FA op requires `dst->ne[3] == 1`. DiT spatial attention has batch = T frames and
temporal attention has batch = 144 positions, so neither fits. Phase 1 uses FA on the CPU
(batch is unlimited there). The Phase 3 HTP path should use `mul_mat` (QK^T), `softmax`,
`mul_mat` (PV), all of which support batching on HTP, if measurement shows that keeping
attention on the CPU forces too many splits. Attention is only 1.4% of the FLOPs, so this
is a split-count decision, not a speed decision.

## D7. Denoise loop, schedule and re-noising stay on the host

The graph computes one v-prediction. Everything else (context re-noising with fresh noise,
v-to-x_start, x_noise, x_pred, the stored clean context, the per-frame noise indices) is
host code. This is also what the reference does, and it keeps the graph free of running
state.

## D8. The last DDIM step is a no-op, keep it anyway

At `noise_idx = 1` the schedule gives `t = 9` and `t_next` clamps to `t`, and the v-DDIM
update with `t_next == t` reproduces `x` exactly (verified numerically: max abs difference
3.8e-6 in fp32). So 100 forwards change state only 99 times. Keep all 100 for parity; the
saving is 1% and not worth a divergence flag.

## D9. VAE is one graph per frame, no conv path

patch 20 with stride 20 is non-overlapping, so the encoder starts with one `mul_mat` on a
1200-wide patch vector, not im2col. The decoder is 12 ViT blocks plus `predictor`. Nothing
in the VAE needs a conv kernel, an unshuffle op or a resize op. Phase 4 therefore reduces to
"where do the 12 blocks run", and its 288 GFLOP per frame (0.08% of the DiT steady state)
sets the priority.

## D10. Reference artifacts for parity

Two artifact sets, both fixed-seed:

1. `dit-v`: one forward at T = 2, 4, 8 with fixed x, t and actions, dumping v plus the
   captured intermediates (x_embedder, t_embedder, external_cond, block 0, block 15, final).
2. `rollout`: a short rollout (4 frames, or the full 32) with a fixed action slice, dumping
   per-step v hashes for frame 0, per-step x_pred hashes for every frame, the final latents,
   and the decoded frame hashes.

The first set is enough to validate a graph layer by layer. The second is the acceptance
gate. Both must reproduce twice with identical hashes before the gate is frozen.

The weights used for a synthetic target must be nonzero everywhere. The vendor initializer
zeroes the adaLN modulation and the final layer, so a model built with its own init returns
`v == 0` exactly and a hash comparison against it accepts any graph error. The harness
overwrites every dumped tensor with a fan-in scaled deterministic stream and records v
statistics in the manifest; a target whose recorded `v.abs().max()` is zero is invalid.

## D11. Non-persistent buffers are derived state, never loaded

The VAE registers `rotary_freqs` per attention block with `persistent=False`, and the DiT
rotary modules cache `cached_freqs` the same way. These tensors are not in `state_dict()`.
The GGUF carries only persistent tensors; the port must recompute the rotary tables from the
grid shape and the schedule constants.

Why this is a decision and not a detail: treating a derived buffer as a weight made two
models with an identical state dict produce different output (measured: 3.4e-3 max on the
prompt latent). The harness now randomizes only dumped tensors and lists the derived names
in the manifest, so an incomplete dump cannot pass silently.

Consequence for W1: the convert script must assert that every non-persistent buffer is
reproducible by a function of shape and constants. `arch-facts.json` records the list.
