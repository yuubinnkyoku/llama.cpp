# W0 status and blockers

## PASS criteria

| criterion | status |
|---|---|
| safetensors structure dumped from the checkpoint | BLOCKED (weights gated, not on host) |
| architecture fixed from code | DONE, see `01-architecture.md` |
| PyTorch reference harness, hashes reproduced twice | harness DONE and reproducible with random weights (`artifacts/reference-harness-selftest.json`); real-weights run BLOCKED |
| op mapping table complete | DONE, see `02-op-mapping.md` |
| list of ops missing from ggml | DONE: none; two need composition |
| graph design decision recorded | DONE, see `03-graph-design.md` D1-D9 |
| license confirmed | NOT_CONFIRMED by owner; code is MIT, weights metadata says MIT, gated card unreadable |

W0 is therefore NOT complete. Everything that does not need the checkpoint is done.

## Deliverables in this phase

| path | content |
|---|---|
| `01-architecture.md` | code-level architecture, measured params, schedule constants, corrections to the plan |
| `02-op-mapping.md` | reference op -> ggml op -> HTP status, FA batch limitation, node census |
| `03-graph-design.md` | D1-D10 decisions (static graph, layout, noise stream, rope, attention, artifacts) |
| `04-cost-model.md` | measured FLOPs, projections, split and elementwise estimates |
| `artifacts/arch-facts.json` | machine-readable probe output |
| `artifacts/reference-harness-selftest.json` | two-run reproducibility evidence for the harness |
| `tools/arch_probe.py` | architecture dump, no weights needed |
| `tools/reference_run.py` | rollout harness with deterministic noise, hashes, capture |

Harness self-test (MEASURED): two independent runs at frames = 2, steps = 2, seed 1234
produced identical per-step x_pred hashes, identical artifact hashes and identical random
init weights (same file hashes). This validates the mechanics, not the model.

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
directory and records seeds and file hashes in `manifest.json`. Run it twice; identical `step_x_pred_sha256` entries and identical artifact hashes
in `manifest.json` are the W0 PASS condition.

The checkpoint keys are expected to match `DiT.state_dict()` and `AutoencoderKL.state_dict()`
exactly (the vendor script loads with `strict=False` for the DiT, which needs a check: a
missing or renamed key would silently leave random weights). `reference_run.py` reports
missing and unexpected keys and fails on any missing key by default; `--allow-missing`
downgrades that to a warning.

## Second-order risk found in W0

The released sampler is 100 steps per frame with a window that grows to 32 frames. That is
6.2 PFLOP for a 32-frame rollout and 154 GiB of weight traffic per steady-state frame. No
single accelerator reaches real time with it (an H100 needs about 1.2 s per frame at
300 TFLOPS effective). This does not block W0, but it should be stated before anyone sets an
fps expectation, and it moves step reduction and quantization up the value list relative to
the plan's original ordering. See `04-cost-model.md`.

## Next actions

1. Owner: accept the gate, download the two checkpoints, confirm the license terms. Then run
   the reference harness twice and record the hashes.
2. Owner decision: whether W1 may proceed on a randomly initialised checkpoint before the
   real weights exist. The reference harness has a `--random-weights` mode that produces a
   complete, deterministic parity target today; a ggml graph can be validated against it
   without the gated files. This does not test weights, only ops and layout, which is exactly
   what W1 needs first.
3. W1 scope, once unblocked: convert script, GGUF fp16, DiT graph per D1-D9, CPU parity on
   `dit-v` artifacts at T = 2, 4, 8 before any rollout run.
