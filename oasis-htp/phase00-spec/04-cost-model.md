# W0 cost model

Measured on the PC (Windows, torch 2.15.0+cpu, fp32 unless stated). Every projection states
its assumption. Nothing here is a device measurement.

## Measured

| quantity | value | method |
|---|---:|---|
| DiT params | 607,943,792 | module count |
| VAE params | 229,246,160 | module count |
| fp16 weights, both | 1.559 GiB | 2 bytes x params |
| DiT FLOP per token | 818,111,730 | `FlopCounterMode`, T = 4 |
| DiT forward T = 2 (288 tok) | 236 GFLOP, 1.95 s | counter + wall clock |
| DiT forward T = 4 (576 tok) | 471 GFLOP, 3.60 s | counter + wall clock |
| DiT forward T = 8 (1152 tok) | 942 GFLOP, 6.59 s | counter + wall clock |
| VAE encode + decode, 1 frame | 288 GFLOP | counter |
| PC dense matmul 1024x1024x4096 fp32 | 193 GFLOPS | wall clock, 8 threads |
| PC dense matmul same, fp16 | 0.2 GFLOPS | torch CPU fp16 is emulated, unusable |

Consequence: the PC reference must run in fp32. The vendor script's
`autocast("cpu", dtype=torch.half)` would be about 1000x slower here.

## Derived per-step and per-frame cost

- T = 32 window: 4608 tokens x 0.818 GFLOP = **3.77 TFLOP per forward**.
- Steady-state frame: 99 effective steps x 3.77 TFLOP = **373 TFLOP**.
- Whole 32-frame rollout: 100 x 144 x sum(T = 2..32) = 7.59M token-passes,
  i.e. **6.2 PFLOP**. sum(T = 2..32) is 527.
- VAE over the same rollout: 32 x 288 GFLOP = 9.2 TFLOP, **0.15%** of the rollout.
- Attention at T = 32: spatial 43 GFLOP + temporal 10 GFLOP per forward, **1.4%** of it.
- Weight traffic: 1.559 GiB re-read on every step, **154 GiB per steady-state frame**.

## Projections (assumption: effective rates, not peak)

| device / rate | per steady-state frame | 32-frame rollout |
|---|---:|---:|
| PC fp32, 150 GFLOPS effective | 2490 s | 11.5 h |
| phone HTP, 5 TOPS effective | 75 s | 20 min |
| phone HTP, 10 TOPS effective | 37 s | 10 min |
| phone HTP, 20 TOPS effective | 19 s | 5 min |
| bandwidth floor, 30 GB/s | 5.5 s | 3 min |
| bandwidth floor, 10 GB/s | 16 s | 9 min |

The first frames are much cheaper: frame i costs 99 x (i+1) x 144 x 0.818 GFLOP, so the
first generated frame is about 1/16 of the steady state.

Implication to carry into Phase 5: the released sampler cannot be real time on any single
accelerator. An H100 at an optimistic 300 TFLOPS effective needs about 1.2 s per
steady-state frame. Any real-time claim implies a different sampler (far fewer steps or a
distilled model), which is not in the released code.

## Split boundary cost

One DiT step has 165 matmuls (10 per block x 16, plus 5). At 99 steps that is 16,335
matmuls per steady-state frame, or 511,500 per rollout.

At the 27B measured split cost of 0.34 to 0.5 ms, matmul-only offload pays 5.6 to 8.2 s per
frame in boundary cost alone. That is the same order as the 19 to 75 s of compute above,
so it is a real term, not noise.

## Elementwise cost if only matmuls move to HTP

Per step, about 20 large elementwise passes per block over 4608 x 1024 values (norm,
modulate mul/add, gate mul, residual add, twice per half), i.e. 1.5G values per step.
At 8 bytes per value (read plus write) that is about 12 GB of traffic per step. At 20 GB/s
that is 0.6 s per step, 60 s per frame, which is larger than the matmul estimate at 5 TOPS.

This is why Phase 3 should instrument both regions before choosing an offload order: with a
100-step loop, the CPU-side elementwise stream and the split boundaries can each exceed the
matmul time. The HTP has kernels for all of these elementwise ops, so whole-step offload
remains the target shape.

## What this changes in the plan

1. Per-frame time, not fps, is the right first metric. The plan already says this; the
   numbers say the gap to real time is about two orders of magnitude, so no fps target
   should be set at all until step count is on the table.
2. Quantization is a bandwidth lever as much as a compute lever: 4-bit weights cut the
   154 GiB per frame to about 39 GiB. Correctness first still applies, but the payoff is
   larger than the plan assumed.
3. VAE work in Phase 4 is a 0.15% item. Attention offload is a 1.4% item. Split structure is
   the item that can dominate.
4. A 32-frame PC reference run is 11.5 h in fp32. Phase 1 gates should use 4 to 5 frame
   rollouts (about 20 min) plus per-step v comparison, and reserve the full rollout for one
   confirmation run.
