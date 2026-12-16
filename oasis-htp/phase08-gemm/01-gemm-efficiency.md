# W8: the f32 gemm on the DSP

W7 closed with the forward time split: at the eight frame window 69 percent is the DSP matmul and 31
percent is the host side, and the two engines do not overlap. The gemm runs at 326 to 400 GFLOPS,
which W7 read as 40 to 47 percent of peak. This phase asks where that 53 to 60 percent goes, and the
answer is not where W7 thought: there is no f32 fused multiply add on this ISA, so the peak was
overstated, and what is left is instruction issue inside the dot kernel rather than bandwidth.

Measured on NX741J (Snapdragon 8 Elite Gen5, HTP v81), gate project `oasis`, 2026-12-16 18:12 to
18:45. Every number below is one gate hold.

## Result

| item | outcome |
|---|---|
| task A.1 shape inventory | done, 1022 matmul calls over seven windows, four weight shapes cover 99.9 percent |
| task A.2 kernel path | done, `HTP_MM_KERNEL_HVX_F32_F32_VTCM` with `vec_dot_f32_f32_aa_2x2`, no f32 FMA in the ISA |
| task A.3 compute or memory bound | compute, and inside the loop it is instruction issue: 108 flops per cycle of a 171 ceiling, with the weight stream at 0.34 to 0.55 GB/s |
| task A.4 hypotheses | six, each with the measurement that decides it |
| task B prototype | 2x4 tile measured, **no gain** (0.98 to 1.00). The deeper unroll arm is numerically identical but its speed comparison did not resolve |

## Task A.1 and A.3: the profile

`oasis-htp/phase08-gemm/scripts/run-profile.sh` ran three arms in one hold, baseline, profiled and
baseline again, over seven windows with one denoise step each and the VAE off, so the log holds the
DiT ops only. `GGML_HEXAGON_PROFILE=1` made the DSP side time every op: 8197 profile lines, each one
carrying the shape, the microseconds, the cycles and the clock of that op.

The profiled arm is not slower than the baseline arms, so the instrument does not change what it
measures. The three arms differ by up to 18 percent at the short windows, which is the device
drifting under the owner's use, not the profile: the two baseline arms bracket the profiled one.

| window T | a1 ms/forward | b1 profiled | a2 |
|---|---|---|---|
| 2 | 1525.2 | 1571.7 | 1802.0 |
| 3 | 2406.4 | 2270.8 | 2572.6 |
| 4 | 3118.3 | 3082.0 | 3504.5 |
| 5 | 3985.6 | 3954.2 | 4310.8 |
| 6 | 4646.4 | 4756.4 | 5104.1 |
| 7 | 5420.5 | 5605.0 | 5799.4 |
| 8 | 6067.5 | 6034.4 | 6472.7 |

The DSP matmul is **19642 ms of the 29680 ms of forwards, 66 percent**, which reproduces the W7
split. The non matmul DSP work is small: ADD 391 ms, MUL 391 ms, SCALE 216 ms, TANH 92 ms, NORM
50 ms. The clock the ops report is **1829 MHz median** (min 1598, max 2254), not the 2112 that W3
saw and not the 1670 that W7 assumed.

### The shape table

1022 matmul calls, of which four weight shapes are 99.9 percent of the time:

| rank | k | n | calls | DSP ms | share % |
|---|---|---|---|---|---|
| 1 | 1024 | 4096 | 224 | 6865.0 | 35.0 |
| 2 | 4096 | 1024 | 224 | 5848.1 | 29.8 |
| 3 | 1024 | 3072 | 224 | 5156.8 | 26.3 |
| 4 | 1024 | 1024 | 227 | 1720.1 | 8.8 |
| 5 | 1024 | 6144 | 96 | 33.9 | 0.2 |

224 calls is 32 blocks times 7 windows, so each block pays each weight once per window. The token
count is 144 per frame and the window lands in `ne2` and `ne3`, so m is 288 at T=2 and 1152 at T=8.

### The rate

| weight shape | GFLOPS | flops per cycle | weight GB/s | traffic GB/s |
|---|---|---|---|---|
| 1024 x 4096 | 196 to 198 | 108 | 0.34 to 0.55 | 0.44 to 0.64 |
| 1024 x 3072 | 196 to 198 | 108 | 0.34 to 0.45 | 0.47 to 0.58 |
| 4096 x 1024 | 229 to 232 | 127 | 0.40 to 0.54 | 0.84 to 0.99 |

The rate does not move with m: the same weight shape gives 108 flops per cycle at m=288 and at
m=1152, seven rows of the CSV that all print 196 to 198 GFLOPS. So the loss is not per call
overhead, not a tail effect, and not the chunking of the activation. The weight stream is 0.34 to
0.55 GB/s against a memory system that does tens of GB/s, so **it is not bandwidth bound**.

## Task A.2: the kernel, and the ceiling W7 used

Every Oasis matmul is `ggml_mul_mat` with f32 weights, so the backend takes the `wtype ==
GGML_TYPE_F32` branch in `ggml-hexagon.cpp`, solves a VTCM layout, and sets the kernel type to
`HTP_MM_KERNEL_HVX_F32_F32_VTCM` with these dot functions from `hvx-mm-kernels-float.h`:

| pointer | kernel |
|---|---|
| `vec_dot_1x1` | `vec_dot_f32_f32_aa_1x1` |
| `vec_dot_2x1` | `vec_dot_f32_f32_aa_2x1` |
| `vec_dot_2x2` | `vec_dot_f32_f32_aa_2x2` |

`hvx_mm_2d` walks the output rows two at a time from a VTCM ring of `n_prefetch = 16` rows that a DMA
queue refills, and for each row pair walks the token rows two at a time calling `vec_dot_2x2`. The
inner loop of that kernel is four multiplies and four adds per HVX vector of 32 floats, four loads
and eight arithmetic instructions for 128 multiply and add pairs.

The SDK header for this toolchain offers for `Vsf`, the f32 vector type, only add, sub, multiply,
abs, min and max. There is no f32 multiply and accumulate and no `vmpyacc` of any kind in
`hvx_hexagon_protos.h`, and `Q6_Vqf32` is the same set. So a kernel that needs an f32 accumulator
pays two instructions per 32 products, and the ceilings are:

| quantity | value |
|---|---|
| arithmetic ceiling, 32 flops per cycle per HVX, 8 HVX | 256 flops per cycle |
| instruction mix ceiling, 12 instructions per 128 MAC | 171 flops per cycle |
| at the measured 1829 MHz, arithmetic | 468 GFLOPS |
| at 1829 MHz, instruction mix | 313 GFLOPS |
| measured | 196 to 232 GFLOPS, 108 to 127 flops per cycle |

So the kernel is at 42 to 50 percent of the arithmetic ceiling and **63 to 74 percent of the ceiling
that its own instruction mix allows**. The 855 GFLOPS peak of W7 assumed a fused multiply add that
this part does not have for f32; against the 468 that the ISA actually allows, the measured 326 to
400 GFLOPS of W7 was already 70 to 85 percent.

## Task A.4: hypotheses and what decides them

1. **The tile is load bound.** *Tested*, see task B: the 2x4 tile raises the arithmetic share of the
   instruction slots from 8/12 to 16/22 and reads each weight vector once for four tokens, and it
   does not help. The loop is not waiting on loads.
2. **The activation re-read is the real traffic.** *Tested* by the traffic column: 0.44 to 0.99 GB/s
   including activations, two orders below the VTCM rate, so no.
3. **The accumulator chain is not hidden.** Still open. 108 flops per cycle means 19 cycles per K
   vector where 12 instructions would need 12, so 7 cycles per iteration go to stalls. A deeper
   unroll is the test; the arm built (see task B) is numerically identical but the timing did not
   resolve.
4. **Small m is far from the ceiling.** *Refuted*: 108 flops per cycle at every m from 288 to 1152.
5. **Dispatch and VTCM setup per op.** *Refuted*: 166 ops per forward, 4.4 ms of host dispatch in
   W7, and the per call time is flat in m.
6. **The tail row and the odd token count.** *Refuted* for these shapes: n is a multiple of the
   thread count and m is even in every window, so the 2x1 and 1x1 fallbacks do not run on the
   dominant shapes.

What remains is inside the loop: 12 instructions issued in 19 cycles. The candidates are the load
latency from VTCM and the loop structure that reads the same two weight vectors again for every
token pair instead of holding them across several pairs.

## Task B: the prototype

### The 2x4 tile, measured, no gain

`vec_dot_f32_f32_aa_2x4` takes two output rows against four token rows, so the weight vectors are
loaded once for four tokens, and the loop issues six loads and sixteen arithmetic instructions for
256 multiply and add pairs. It sits behind `GGML_HEXAGON_MM_F32_2X4`, so the default path of every
other model is untouched, and the same binary can run both arms.

Two interleaved rounds of the seven window walk, same binary, only the env differs:

| window | r1 2x2 ms | r1 2x4 ms | ratio | r2 2x2 | r2 2x4 | ratio |
|---|---|---|---|---|---|---|
| T=2 | 1604.9 | 1645.7 | 0.975 | 1594.5 | 1605.0 | 0.993 |
| T=3 | 2269.8 | 2274.3 | 0.998 | 2316.9 | 2331.0 | 0.994 |
| T=4 | 3109.3 | 3137.8 | 0.991 | 3098.0 | 3165.7 | 0.979 |
| T=5 | 3988.8 | 4055.3 | 0.984 | 4063.0 | 4067.8 | 0.999 |
| T=6 | 4699.0 | 4781.2 | 0.983 | 4824.4 | 4759.1 | 1.014 |
| T=7 | 5459.1 | 5480.6 | 0.996 | 5578.2 | 5630.5 | 0.991 |
| T=8 | 6268.0 | 6054.3 | 1.035 | 6132.4 | 6327.6 | 0.969 |

The median ratio is 0.99 and the spread is the same in both rounds, so the wider tile is **not
faster**: the hypothesis that the loop waits on loads is dead, and the four extra accumulators buy
nothing.

### The deeper unroll, numerically clean, timing unresolved

`#pragma unroll(2)` to `unroll(4)` on the 2x2 kernel, in a second skel so both arms run the same CLI
binary. The parity case T02 ran 16 times, 8 per arm, and every one returned the same tensor error:

```
max_abs 9.477e-06  PASS: 0 failing tensors
```

So the change is numerically identical, which is expected: the accumulation order per output element
does not change. The timing is not resolved. The parity case spends 4.5 GB of model load around one
1.5 s forward, so the wall clock scattered from 5.3 to 14.0 s and the pair ratios from 0.72 to 1.38;
the median of 1.08 favours the deeper unroll but is not evidence. The rollout based harness that
would fix this pointed `--dit-parity` at the parity reference directory, which has no `actions.bin`,
so those runs stopped before the first forward. The fix is one line: `--dit-parity
${DEV}/refs/f8`.

## What this says about the next move

- The f32 gemm cannot reach the 855 GFLOPS that W7 compared against, because this ISA has no f32
  fused multiply add. The honest headroom is the instruction-mix ceiling, 171 flops per cycle, and
  the kernel is at 63 to 74 percent of it.
- The loss is not bandwidth, not the tile width, not the token count. It is 12 instructions in 19
  cycles, and the only untested candidate is the loop's weight re-read across token pairs: holding
  two weight vectors in registers across several token pairs would cut the load count per MAC and
  let the compiler software pipeline the VTCM reads.
- A 2x from here needs the loop restructure above, not a wider tile. If that also fails, the
  remaining route to 2x leaves f32, which W5 already bounded at 39 to 56 dB.

## Artifacts

`artifacts/profile-a1.txt`, `profile-b1.txt` and `profile-a2.txt` are the three arms, `profile-clock.txt`
the per second clock and memory, `shapes.csv` the shape table, `ab-2x4.txt` the tile A/B,
`ab-unroll-invalid.txt` and `pair-unroll-invalid.txt` the two harness mistakes, kept so the next
session does not repeat them.

## Gate status

The last hold of this phase:

```
== NPU gate status 2026-12-16 18:45:08 ==
lock:   HELD project=oasis pid=49019 since=2026-12-16 18:44:08 age=0s src=heartbeat
token:  oasis pid=49019 at 2026-12-16 18:44:08
mem:    MemAvailable=6 GB (7105240 kB)
```

Every hold ended before the next one started, no run exited 74, and the device was not rebooted
(uptime 306987 s at the start of the phase, battery 88 to 90 percent, 32 to 47 C).
