# W4: speed axis - Q6_K step sweep, step-skip, and quantization

- Worktree: `D:\ghq\github.com\yuubinnkyoku\llama.cpp-w0`, branch `codex/llada-w0-arch`
- W4 base: `1904fdab7` (W3 erratum). W4 changes are this directory and optional `examples/diffusion` additions.
- Device: NX741J, `192.168.55.12:5555`, project `llada`, gate via `D:\npu-gate\gate.sh`.
- All formal Task A/B/C runs: early-stop off, algorithm 4 greedy unless stated, `-ngl 33`, block length 32.
- Short answer: W4 **did not reach wall median <=25 s**. The best valid candidate found is
  **IQ4_XS, steps/block 32**: 8/8 natural, machine 0, median wall 30,760 ms. This is 29.4% below
  W3's off median 43,585 ms, but still 5.8 s above the target. Vibe makes the adoption decision.

## 0. Task 0 erratum (done)

`1904fdab7` `llada-htp: correct W3 preset §0 to six clauses (erratum)` removes the obsolete §0
item 7 from `llada-htp/phase03-termination/07-production-preset.md` and records the correction.
This was committed alone before any W4 data. I did not edit `07-production-preset.md` in W4.

## 1. Prerequisite: W1.1 did not measure Q6_K

`git show 3aaea5066:llada-htp/phase01-terminal/scripts/run-probe-device.sh` contains
`MODEL=...iLLaDA-8B-Instruct-Q4_0.gguf`. W1.1 scripts 18-21 call that runner without
`MODEL_PATH`. Thus W1.1's step sweep was Q4_0, not Q6_K. W4 Task A is the first Q6_K steps sweep
under the current quality gate.

## 2. Task A: Q6_K steps/block sweep

Fresh one-gate session 2026-12-20 23:13 to 2026-12-21 00:34, 5 points x 8 prompts x 3 runs =
120 runs. `--diffusion-steps = steps/block * 5`: 160/120/80/60/40. Expected forward count =
4*steps/block+1: 129/97/65/49/33.

| steps/block | forward (actual / expected) | internal median ms | wall median ms | per-forward ms | tok/s internal | tok/s wall | manual natural | mechanical natural | PASS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 32 | 129 / 129 | 34,183.0 | 51,565.0 | 264.98 | 3.74 | 2.48 | 8/8 | 8/8 | YES |
| 24 | 97 / 97 | 25,516.4 | 42,305.0 | 262.57 | 5.02 | 3.03 | 6/8 | 8/8 | no |
| 16 | 65 / 65 | 17,164.1 | 34,050.0 | 263.96 | 7.46 | 3.76 | 5/8 | 7/8 | no |
| 12 | 49 / 49 | 13,006.2 | 29,905.0 | 265.43 | 9.84 | 4.28 | 2/8 | 8/8 | no |
| 8 | 33 / 33 | 8,882.3 | 26,785.0 | 269.16 | 14.41 | 4.78 | 1/8 | 4/8 | no |

- These medians are medians of the 24 runs per point (3 repeats x 8 prompts). Per-prompt medians
  then median across 8 give the same conclusion (see `evidence/w4-steps-validation.json`).
- All 120 runs rc0; all 8 prompts have identical output hashes across r1/r2/r3; all expected
  forward counts match; max peak_swap_kb = 54,784 (<1 GiB).
- Only s32 passes the W2 quality gate. s24 and s12 were mechanically clean but had damaged text.
  s16 had chat collapsed. s8 had four mechanical flags. DSH manual labels are in
  `evidence/w4-step-manual.json`; full text is in `evidence/w4-step-quality.json`.
  - s24: code `basic basic`, code2 `theing / s[::-::-1]` (6/8 natural).
  - s16: chat `let let ...` loop; dialogue2 `LetFirst,: / donick`; code2 `that ways / both's`
    (5/8 natural).
  - s12: malformed `think>` marker, `I use and b`, quote repetition, `the it's / eyes reflects`,
    `LetFirst`, `Theing` (2/8 natural).
  - s8: code/chat/dialogue2/code2 collapsed or damaged, math2/explain1/knowledge1 damaged
    (1/8 natural).
- s32 reuses the W2 Q6_K outputs exactly (all 8 token sequences equal). Therefore the W2 quality
  gate is preserved at s32 only.
- Speed conclusion: s24 (worst case lower wall) is still 42.3 s in this session. No s point below
  s32 passes. The W4 fixed cost grew during this session (section 6), so the absolute numbers are
  not directly comparable with W3; relative results in one session are valid.

Artifacts: `evidence/w4-steps-validation.json`, `evidence/w4-steps-summary.md`,
`evidence/w4-step-quality.json`, `evidence/w4-step-manual.json`, `scripts/validate_w4_steps.py`.

## 3. Task B: step-skip and other algorithms

### B1: non-uniform step-skip

Because s16 and s24 failed, I added an opt-in CLI flag, default off:

- `--diffusion-step-skip high-noise|low-noise`
- `high-noise`: cumulative transfers proportional to ((i+1)/T)^2 (more steps early, when mask
  ratio is high).
- `low-noise`: cumulative transfers proportional to ((i+1)/T)^0.5 (more steps late).
- Default (`step_skip_mode=0`) calls the original `get_num_transfer_tokens`; the default path is
  bit-identical (host math32 hash 8a24eb62... after the change).
- Changes: `examples/diffusion/diffusion.h`, `diffusion.cpp`, `diffusion-cli.cpp`, `README.md`.
  No other modules.

Measured at s16 and s24, 8 prompts x 1 repeat, early-stop off, n_forward 65/97:

| schedule | steps/block | mechanical natural | manual pass |
| --- | ---: | ---: | --- |
| high-noise | 16 | 8/8 | no |
| low-noise | 16 | 5/8 | no |
| high-noise | 24 | 7/8 | no |
| low-noise | 24 | 4/8 | no |

High-noise s16 had machine flags 0, but DSH manual review found `Maybe'something`, punctuation
fragments, an unclosed `think>` marker, `theing-l` loops and `missingicking`. All 32 runs rc0;
n_forward 65 for s16 and 97 for s24; max peak_swap_kb 54,528 (<1 GiB).
Details: `evidence/w4-step-skip-quality.json`, `evidence/w4-step-skip-manual.json`,
`evidence/w4-task-b-summary.md`.

### B2: implemented algorithms other than 4 at s32

One gate session, 32 runs, 8 prompts per algorithm, no greedy. The CLI rejects
`--diffusion-greedy` for algorithms other than 4, so this comparison mixes algorithm and sampler
semantics and is only a negative screen.

| algorithm | greedy | n_forward | mechanical natural | manual natural | pass |
| ---: | --- | ---: | ---: | ---: | --- |
| 0 | off | 123 | 8/8 | 0/8 | no |
| 1 | off | 129 | 8/8 | 0/8 | no |
| 2 | off | 129 | 8/8 | 2/8 | no |
| 3 | off | 129 | 7/8 | 0/8 | no |

Algorithm 0 reached n_forward 123 for all 8 prompts while n_output_tokens stayed 128
(early_stop_enabled=false). All runs rc0; max peak_swap_kb 54,528. No algorithm other than 4
passes the W2 gate. Data: `evidence/w4-algorithm-quality.json`,
`evidence/w4-algorithm-manual.json`.

## 4. Task C: quantization

### Quantization evidence

Host quantization with `llama-quantize.exe BF16 ... <type> 16`, all exit0. All 290 tensors / 40
metadata. Full architecture facts are in `evidence/meta/w4-*-archfacts.{json,md}`.

| type | bytes | tensor types | sha256 |
| --- | ---: | --- | --- |
| Q5_K_M | 5,460,557,312 | F32 65 / Q5_K 192 / Q6_K 33 | 88836c8ac3019d50553d0b4e27acb1402368582ca3a233260e49888045139255 |
| Q4_K_M | 4,713,971,200 | F32 65 / Q4_K 192 / Q6_K 33 | 65bb22ea09efcc2c34a4e228e5edb923aa8771b5c3769f4b545be6aa7636d12b |
| IQ4_XS | 4,294,016,512 | F32 65 / IQ4_XS 188 / Q5_K 36 / Q6_K 1 | c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346 |

No fourth type was quantized. No Q5_0 was attempted.

### C1: math, 64 new tokens, s32 fixed, 3 runs each

One gate session; each model was pushed, SHA-checked, run 3 times, then removed (IQ4_XS was left
on the device for C2). All 9 runs rc0, n_forward 65, all 3 output hashes identical per quant.

| type | median internal ms | median wall ms | per-forward ms | tok/s internal | tok/s wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q5_K_M | 10,059.7 | 18,560 | 154.76 | 6.36 | 3.45 |
| Q4_K_M | 9,176.8 | 15,440 | 141.18 | 6.97 | 4.15 |
| IQ4_XS | 8,093.7 | 13,400 | 124.52 | 7.91 | 4.78 |

Speed rank: IQ4_XS > Q4_K_M > Q5_K_M. Top2 for C2: IQ4_XS, Q4_K_M.
Artifact: `evidence/w4-c1-summary.md`, `evidence/meta/w4-c1-summary.json`.

### C2: 128-token, 8 prompts x 3 runs, s32 fixed

Both top2 pass the W2 gate: 8/8 DSH manual natural and machine0, all 3 repeats hash-identical,
n_forward 129, early-stop off. Max peak_swap_kb: IQ4_XS 0; Q4_K_M 137,472 (<1 GiB).

| type | median internal ms | median wall ms | per-forward ms | tok/s internal | tok/s wall | manual | mechanical | PASS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| IQ4_XS | 22,366.4 | 30,760.0 | 173.38 | 5.72 | 4.16 | 8/8 | 8/8 | YES |
| Q4_K_M | 26,941.5 | 39,725.0 | 208.85 | 4.75 | 3.22 | 8/8 | 8/8 | YES |

- C2 was interrupted by the Q4_K_M push Broken pipe. IQ4_XS C2 completed before the disconnect;
  Q4_K_M C2 resumed later. C2 timing is cross-session and not used for the speed ranking. C1 is
  the same-session ranking.
- **Best valid candidate: IQ4_XS, s32.** Against the W4 s32 off baseline, internal is 34.6%
  lower and wall is 40.3% lower. Against W3 Q6_K off median wall 43,585 ms, the reduction is
  29.4%; against W3 production on median 42,090 ms it is 26.9%. The absolute target 25,000 ms is
  not reached: 30,760 ms is 5,760 ms above it.
- Early-stop was off in all W4 runs. I did not measure IQ4_XS with `--diffusion-early-stop`
  enabled, so no combined-speed claim is made.
- Q5_K_M did not receive a 128-token quality run (only top2 got C2 per the task). Q4_K_M is
  slower than IQ4_XS and is not the candidate.
- Quality text: `evidence/w4-c2-IQ4_XS-quality.json`,
  `evidence/w4-c2-Q4_K_M-quality.json`; manual: `evidence/w4-c2-manual.json`; summary:
  `evidence/w4-c2-summary.md`.

## 5. Task D

Optional Stage B step-level early stop was not implemented or measured. No claim.

## 6. Task E: fixed-cost decomposition

Full numbers: `evidence/w4-fixedcost.json`, `evidence/w4-fixedcost-summary.md`.

- W4 s32 r1 (n=8): median t_params 10.741 s, median wall-internal 11.341 s.
- W4 s32 r2/r3: t_params median 16.730 / 16.516 s; wall-internal 17.583 / 17.020 s.
- Residual `wall - internal - t_params` all 120: mean 0.725 s, median 0.674 s.
- First two runs after reconnect (same Q6_K file): t_params 8.078 s then 7.588 s (-0.49 s, -6.1%).
  This is consistent with a small first-read warmup, but the prompt changed; it is not a controlled
  page-cache measurement. By round 2, t_params rises to ~16.7 s: device/thermal drift is larger
  than any cache effect. W4 does not support a large page-cache benefit.
- Phase split from W3's verbose `q6_math32_check.log` (Q6_K, c128): model metadata starts
  0.100 s; load_tensors 33/33 offloaded at 0.897 s; model load/HTP offload continues to
  `llama_context` at 4.085 s; context/scheduler reserve finishes 7.141 s; diffusion_params
  7.152 s; internal ends ~8.897 s; wall ends 9.210 s. So wall-internal 7.46 s is about 4.09 s
  model load (55%), 3.06 s context/scheduler reserve (41%), ~0.31 s startup/teardown residual.
  The 128-token c192 case measured 10-11 s pre-generation in round 1.
- No new instrumentation code was added for Task E. Existing runner wall/internal and probe log
  timestamps were enough.

## 7. Verification, gate, and deviations

- Default-off host regression after the B1 code change: Q6_K math32 output hash
  `8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6`, equal to W2. sdot count
  remains **1120**. New Android probe SHA256 207f81d4...; see `evidence/meta/w4-b1-probe-hash.txt`.
- All formal measurements used `--min-mem 9`. All rc0 except the two interrupts (first sweep rc255
  device offline; Q4_K_M push rc1 Broken pipe) recorded in `evidence/w4-incidents.md`.
  No W4 log contains GATE_LOST, GATE_TIMEOUT, or GATE_MEM_LOW.
- Screen: stored original `30000/0` was never overwritten. Before restore it was `14400000/15`;
  W3 `51-w3-restore-screen.sh` changed it back to `30000/0` at 15:22:21. Final gate status:
  `lock: free`, `token: (none)`, `MemAvailable=9 GB (9898200 kB)`.
- W4 had two adb interruptions and a pause for owner reconnect (8 h 10 min plus 10 h 15 min).
  I asked the owner instead of staying autonomous; this lost wall-clock time. I resumed without
  further questions after the owner's instruction. All deviations, the token-clear race, the
  unexplained 27b FORCE_RELEASE in the gate audit, the `w4-incidents.md` log overwrite, and the
  final device model state are self-reported in `evidence/w4-incidents.md`.
- Final device state: Q4_K_M is the last model left on the device by the C2 script; no production
  preset was changed and no adoption is declared.

## 8. Evidence index

- `evidence/results/`: 723 final W4 result files (241 runs x json/log/metrics).
- `evidence/pre-outage-results/`: the 83-run partial sweep (249 files) plus its mechanical summary.
- `evidence/gate/`: 15 W4 gate logs plus the audit-window excerpt.
- `evidence/texts/`: decoded manual-review texts for steps, algorithms, high-noise, and C2.
- `evidence/meta/`: quantization facts, W3 regression, C1 summary, binary hashes.
- `scripts/`: 10,11,12,15,16,17,20,21 plus `validate_w4_steps.py` and the algorithm runner.

Recommended next owner actions: Vibe reviews the W4 report. DSH's recommendation is to consider
IQ4_XS at s32 as the new valid speed candidate (W2 gate passed), and not claim the 25 s goal was
met. A future run can test early-stop + IQ4_XS and the 07 production preset speed expectations.
