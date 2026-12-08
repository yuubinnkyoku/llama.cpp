# W0 status and blockers

## PASS criteria

| criterion | status |
|---|---|
| safetensors structure dumped from the checkpoint | BLOCKED (weights gated, not on host) |
| architecture fixed from code | DONE, see `01-architecture.md` |
| PyTorch reference harness, hashes reproduced twice | harness DONE and reproducible, now with nonzero weights (`artifacts/parity-evidence.json`); real-weights run BLOCKED |
| harness equals the vendor rollout loop | DONE: bit identical on every frame at 4 frames x 4 steps, see `tools/vendor_loop_parity.py` |
| op mapping table complete | DONE, see `02-op-mapping.md` |
| list of ops missing from ggml | DONE: none; two need composition |
| graph design decision recorded | DONE, see `03-graph-design.md` D1-D11 |
| license confirmed | NOT_CONFIRMED by owner; code is MIT, weights metadata says MIT, gated card unreadable |

W0 is therefore NOT complete. Everything that does not need the checkpoint is done.

## Deliverables in this phase

| path | content |
|---|---|
| `01-architecture.md` | code-level architecture, measured params, schedule constants, corrections to the plan |
| `02-op-mapping.md` | reference op -> ggml op -> HTP status, FA batch limitation, node census |
| `03-graph-design.md` | D1-D11 decisions (static graph, layout, noise stream, rope, attention, derived state, artifacts) |
| `04-cost-model.md` | measured FLOPs, projections, split and elementwise estimates |
| `artifacts/arch-facts.json` | machine-readable probe output |
| `artifacts/parity-evidence.json` | two-run reproducibility plus the vendor-loop cross-check |
| `tools/arch_probe.py` | architecture dump, no weights needed |
| `tools/reference_run.py` | rollout harness with deterministic noise, hashes, capture |
| `tools/vendor_loop_parity.py` | runs the vendor `generate.py` loop from source and compares latents |

## What random-weight mode actually validated, and the bug it hid

The first version of the self-test reported two identical runs and was treated as
reproducibility evidence. Verification against the vendor loop showed it proved almost
nothing, and it had also hidden a layout bug. Both are corrected.

1. The vendor initializer zeroes `final_layer.linear.weight` and every
   `*_adaLN_modulation[-1]` weight. A model built with its own init therefore returns
   `v == 0.0` exactly, whatever the input. The first self-test hashes were the DDIM update
   of pure noise, not a model output. MEASURED: `v.abs().max() == 0.0` before the fix.
   `--random-weights` now overwrites every dumped tensor with fan-in scaled normals from the
   splitmix stream, so all 302 DiT and 228 VAE tensors are nonzero and exercised.
   MEASURED after the fix: `v.abs().max()` is 8.2 to 9.5 with std 2.5.
2. The harness fed the encoder output to the latents with `reshape(1, 1, 16, 18, 32)`.
   `encode` returns `(b, h*w, c)`, so this was a scramble, not a transpose, and it only
   went unnoticed because the DiT output was zero. It is now
   `reshape(1, 18, 32, 16).permute(0, 3, 1, 2)`, which matches the reference `rearrange`.
3. Non-persistent buffers are not in `state_dict()`. The VAE registers
   `rotary_freqs` with `persistent=False`, so randomizing it made the dumped weights an
   incomplete description of the model and a reload could not reproduce the run. The
   randomizer now touches only dumped tensors and reports the rest as derived state.

The lesson for Phase 1: a parity target is only valid if the model output is nonzero. Check
`v` statistics before trusting any hash.

## Evidence

`artifacts/parity-evidence.json` records, at 4 frames x 4 steps, seed 1234, vendor action
file `snippy.actions.pt`:

- two independent harness runs with identical per-step hashes, artifact hashes and weight
  files;
- the vendor `generate.py` loop executed from its own source with only the input plumbing,
  the step count and the noise source replaced, producing bit-identical latents for every
  frame, including the encoded prompt latent;
- the noise calls consumed in the expected order with the expected shapes, which is what
  proves the context-noise ordering matches D4.

## Blocker: model weights

`Etched/oasis-500m` is `gated: auto`. Anonymous requests return
"Access to model Etched/oasis-500m is restricted". There is no HF token on this host
(`HF_TOKEN` unset, no `~/.cache/huggingface` credentials), and no copy of
`oasis500m.safetensors` or `vit-l-20.safetensors` anywhere on this machine (checked
`D:\models`, `C:\Users\yuubi`, whole `D:` and `C:` up to depth 4).

Owner steps, once the gate is accepted in the browser and a token exists:

```
huggingface-cli login
huggingface-cli download Etched/oasis-500m oasis500m.safetensors vit-l-20.safetensors \
    --local-dir D:/models/oasis-500m
```

Then, from the repo root:

```
python oasis-htp/tools/reference_run.py --ref-dir <open_oasis_master copy> \
    --weights D:/models/oasis-500m/oasis500m.safetensors \
    --vae-weights D:/models/oasis-500m/vit-l-20.safetensors \
    --out oasis-htp/phase00-spec/artifacts/ref-4f --frames 4 --steps 0
```

`--steps 0` means the full 100-step schedule. The script refuses to overwrite an artifact
directory and records seeds and file hashes in `manifest.json`. Run it twice; identical
`step_x_pred_sha256` entries and identical artifact hashes in `manifest.json` are the W0
PASS condition.

Two optional inputs make the reference match the vendor demo instead of using generated
stand-ins: `--actions <sample_data>/<clip>.actions.pt` (the 1200-entry action file from the
Space, already exercised) and `--prompt-bin <file>` (raw float32 3x360x640 frame in [0, 1]).
Without them the harness synthesises a deterministic prompt and action sequence.

The checkpoint keys are expected to match `DiT.state_dict()` and `AutoencoderKL.state_dict()`
exactly (the vendor script loads with `strict=False` for the DiT, which needs a check: a
missing or renamed key would silently leave random weights). `reference_run.py` reports
missing and unexpected keys and fails on any missing key by default; `--allow-missing`
downgrades that to a warning. This matters more now that the zero-weight trap is known: a
silently missing key is exactly how a weight is left untrained and invisible.

## Second-order risk found in W0

The released sampler is 100 steps per frame with a window that grows to 32 frames. That is
6.2 PFLOP for a 32-frame rollout and 154 GiB of weight traffic per steady-state frame. No
single accelerator reaches real time with it (an H100 needs about 1.2 s per frame at
300 TFLOPS effective). This does not block W0, but it should be stated before anyone sets an
fps expectation, and it moves step reduction and quantization up the value list relative to
the plan's original ordering. See `04-cost-model.md`.

## Vendor code does not run on a current stack

`generate.py` does `from torchvision.io import read_video, write_video`. torchvision 0.29
dropped video I/O, so this import fails with `AttributeError`. The parity tool shims the two
names; anyone reproducing the vendor script directly needs an older torchvision or torchcodec.
Also `generate.py` calls `torch.load` on `.pt` checkpoints with `weights_only` defaulting to
True in torch 2.6+, which would reject a plain state dict. Not a blocker for us, but it means
"run the vendor script unmodified" is not a reachable reference on this host.

## Next actions

1. Owner: accept the gate, download the two checkpoints, confirm the license terms. Then run
   the reference harness twice and record the hashes.
2. Owner decision: whether W1 may proceed on the deterministic random checkpoint before the
   real weights exist. The random checkpoint now exercises every tensor, so a ggml graph can
   be validated against it op by op without the gated files. This tests ops and layout, not
   weights, which is exactly what W1 needs first.
3. W1 scope, once unblocked: convert script, GGUF fp16, DiT graph per D1-D11, CPU parity on
   `dit-v` artifacts at T = 2, 4, 8 before any rollout run.
