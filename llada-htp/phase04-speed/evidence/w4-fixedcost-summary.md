# W4 Task E: fixed-cost and launch-overhead decomposition

The per-run wall is the runner's /proc/uptime delta. The probe log records timestamps relative to
process start. `diffusion_params` is printed immediately before `diffusion_generate`; therefore
`wall - internal = t_params + small startup/teardown residual`.

## 128-token sweep (120 logs)

| measurement | value |
| --- | ---: |
| first run after 8 h reconnect: `w4_step_s32_r1_math` t_params | 8.078 s |
| second run: `w4_step_s32_r1_code` t_params | 7.588 s |
| s32 r1 (n=8) median / mean t_params | 10.741 / 10.456 s |
| s32 r1 (n=8) median / mean wall-internal | 11.341 / 11.232 s |
| s32 r2 (n=8) median / mean t_params | 16.730 / 16.869 s |
| s32 r2 (n=8) median / mean wall-internal | 17.583 / 17.576 s |
| s32 r3 (n=8) median / mean t_params | 16.516 / 16.479 s |
| s32 r3 (n=8) median / mean wall-internal | 17.020 / 17.194 s |
| residual (wall-internal-t_params), all 120: mean / median | 0.725 / 0.674 s |

- The first two runs in the session (same weight file) differ by -0.49 s (-6.1%) for t_params. This
  is the sign expected for first-read warming; it is small and not controlled because the prompt
  changed. It does not explain the main 10-11 s cost.
- The 1st vs 2nd full-round difference is the opposite sign: t_params rises from 10.7 to 16.7 s
  after the first 40 runs. It is a device-state/thermal drift, not page-cache warming. W3's cold/warm
  page-cache hypothesis is not supported as a large effect by W4.
- The W4 s32 baseline (all 24 runs: median internal 34.183 s, wall 51.565 s) is slower than W3
  (30.64 / 41.1 s) because this session's pre-generation cost is ~11 s in r1 and ~17 s in r2/r3.
  Therefore W4 speed conclusions are made from the same-session sweep comparisons.

## Phase split from verbose W3 Q6_K math32 log (one example; same model stack)

Timestamps (seconds from process start) in
`../../phase02-quality/evidence/results/q6_math32_check.log`:

| marker | timestamp | interval |
| --- | ---: | ---: |
| llama_model_loader metadata start | 0.100 | |
| load_tensors 33/33 offloaded (weights/HTP buffers) | 0.897 | model load reaches offload at ~0.8 s |
| llama_context constructing | 4.085 | the rest of model load/HTP offload: ~3.19 s |
| sched_reserve final | 7.141 | context/reserve: 3.056 s |
| diffusion_params | 7.152 | chat-template parser: 0.011 s |
| diffusion step 0 callback | 7.153 | start of internal timing |
| total time end | ~8.897 | internal 1.745 s |
| wall end | 9.210 | startup/teardown residual ~0.31 s |

Thus this example's wall-internal 7.46 s is roughly 4.09 s model load+HTP offload (55%),
3.06 s context/scheduler reserve (41%), and ~0.31 s residual. With the 128-token ctx/ub
(c192 vs this verbose c128 run), the W4 measured pre-generation cost was 10-11 s in the first
round. Load time is the dominant fixed term; context reserve is second.

- No extra instrumentation code was added for Task E: the existing probe log timestamps and the
  runner's wall/internal values were sufficient. Raw per-run data: `w4-fixedcost.json`.
