# W8: the f32 gemm on the DSP

W7 closed with the forward time split: at the eight frame window 69 percent is the DSP matmul and
31 percent is the host side, and the two engines do not overlap. The gemm runs at 326 to 400 GFLOPS,
which W7 read as 40 to 47 percent of peak. This phase asks where that 53 to 60 percent goes, and
starts with the kernel rather than with a rewrite.

Result: the kernel path is identified and its arithmetic ceiling is computable from the ISA, but the
device left adb at 17:25:38 on 2026-12-16 and did not come back, so **the shape inventory, the
measured cycles and the prototype are not done**. What is below is the part that does not need the
device, plus the scripts that produce the rest in one gate call each.

## Task A.2: which kernel runs, and what it can do

### The path

Every Oasis matmul is `ggml_mul_mat` with f32 weights, so the host side of the backend takes the
`wtype == GGML_TYPE_F32` branch (`ggml/src/ggml-hexagon/ggml-hexagon.cpp`, the `else` branch after
`GGML_TYPE_F16`) and asks `htp_mm_hvx_solve_vtcm_params` for a layout. When a layout fits, the kernel
type is `HTP_MM_KERNEL_HVX_F32_F32_VTCM` and the kernel function pointers are set in
`matmul-ops.c`:

| pointer | kernel |
|---|---|
| `vec_dot_1x1` | `vec_dot_f32_f32_aa_1x1` |
| `vec_dot_2x1` | `vec_dot_f32_f32_aa_2x1` |
| `vec_dot_2x2` | `vec_dot_f32_f32_aa_2x2` |

all three in `ggml/src/ggml-hexagon/htp/hvx-mm-kernels-float.h`. No f16 conversion and no HMX: the
f32 branch sets `need_quant = false`, `quant_task_func = NULL`, and the op type string is `f32-f32`,
so the W3 note that "the f32 path uses hvx-tiled kernels" is right for the dispatcher but the tile
is a dot product kernel, not a tiled gemm.

### The tile

`hvx_mm_2d` (`matmul-ops.c`) walks the output rows `ir0` two at a time and, for each row pair, walks
the token rows `ir1` two at a time, calling `vec_dot_2x2` for a 2x2 output tile. The weights come
from a VTCM ring of `n_prefetch = 16` rows that a DMA queue refills while the kernel computes; the
activations are staged in VTCM by the layout solver, in `m_chunk` rows per pass when the whole
activation does not fit in the 8 MB of VTCM that `hwinfo` reports. Rows of the output are split
across the session's threads, so with 8 threads each thread owns n/8 rows.

### The arithmetic, and why 855 GFLOPS is not reachable

`vec_dot_f32_f32_aa_2x2` keeps four accumulators (two output rows times two token rows) and its
inner loop over K is four multiplies and four adds per HVX vector of 32 floats:

```c
r0_c0_sum = HVX_OP_ADD_F32(r0_c0_sum, HVX_OP_MUL_F32(r0_sf, c0_sf));
```

That is 8 vector instructions for 2 x 2 x 32 = 128 multiply and add pairs, so 16 MAC per arithmetic
instruction, or **32 flops per cycle per HVX** when the unit issues one vector instruction per cycle.

There is no f32 fused multiply add in this ISA, which is the point W7 missed. The SDK header
(`Hexagon_Tools/19.0.07/Tools/libnative/include/hvx_hexagon_protos.h`) offers for `Vsf`, the f32
vector type, only

```
Q6_Vsf_vadd_VsfVsf   Q6_Vsf_vsub_VsfVsf   Q6_Vsf_vmpy_VsfVsf   Q6_Vsf_vabs_Vsf
Q6_Vsf_vmax_VsfVsf   Q6_Vsf_vmin_VsfVsf   Q6_Vsf_vfmax_VsfVsf  Q6_Vsf_vfmin_VsfVsf
Q6_Vsf_vdmpyacc_VsfVhfVhf   (accumulate half floats, not f32)
```

and `Q6_Vqf32` is the same set without an accumulate. A kernel written the obvious way, one multiply
and one add per accumulator without a funnel, therefore runs at 16 MAC per cycle, and the ceiling of
the whole HTP for f32 is

| quantity | value |
|---|---|
| flops per cycle per HVX, f32 without FMA | 32 |
| HVX units per HTP (from `hwinfo`) | 8 |
| flops per cycle, whole HTP | 256 |
| ceiling at the 2112 MHz that W3 read from cycles per usec | 540 GFLOPS |
| ceiling at the 1.67 GHz that W7 assumed | 427 GFLOPS |
| W7 measured | 326 to 400 GFLOPS |

So the honest efficiency is 60 to 74 percent at the measured clock, not 40 to 47 percent, and the
distance to 100 percent is the pipeline: latency hiding, the DMA ring, and the tail of the last row.

## Task A.1 and A.3: the measurement that is ready to run

`oasis-htp/phase08-gemm/scripts/run-profile.sh` runs three arms in one gate hold, baseline, profiled
and baseline again, over seven windows with one denoise step each, and the VAE off so the log holds
the DiT ops only. It sets `GGML_HEXAGON_PROFILE=1`, which makes the DSP side time every op and print

```
profile-op MUL_MAT|<names>|<dims>|<types>|<strides>|<kparams>|usec N cycles N start N mhz F
```

for each node, so the same line carries the shape (`k:n x k:m -> n:m`), the DSP microseconds, the
DSP cycles and the clock the op actually ran at. That single line set answers all three questions at
once:

- **shape inventory**: sum the microseconds per shape group, which is the time weight that A.1 asks
  for, and the flops come from `2*n*m*k`.
- **compute or memory bound**: flops per cycle per shape against the 256 of the table above says how
  far the kernel is from its own ceiling, and weight bytes per second says whether the DMA ring is
  the limit instead.
- **HVX utilisation**: flops per cycle divided by 256 is the utilisation of the eight units, without
  trusting any clock assumption, because the profile reports cycles and microseconds of the op
  itself.

`oasis-htp/phase08-gemm/scripts/sum-profile.py` turns those lines into the shape table (calls, DSP
ms, share, GFLOPS, flops per cycle, weight GB/s) plus the same grouped by weight shape.

## Task A.4: the hypotheses, each with the measurement that kills or keeps it

1. **The tile is load bound, not arithmetic bound.** The 2x2 tile issues four vector loads and eight
   arithmetic instructions per K step, so one load per two arithmetic instructions. A 4x2 tile
   (four output rows, two token rows) issues six loads for sixteen arithmetic instructions and reads
   each activation vector once per four rows instead of once per two. *Test*: measured flops per
   cycle of the dominant shape; if it is well under 256 while the weight stream is far under the
   L2 rate, the kernel waits on the VTCM read port and the wider tile wins.
2. **The activation re-read is the real traffic.** With the 2x2 tile each activation vector is read
   n/2 times per matmul, which for the large `n` shapes is far more VTCM traffic than the weight
   stream. *Test*: the weight GB/s column against the VTCM read rate implied by flops per cycle.
3. **The accumulator dependency chain is not hidden.** `vec_dot_2x2` has four independent
   accumulators, which covers a four to six cycle vector latency only if the compiler schedules the
   four multiplies before the adds. *Test*: compare the 1x1, 2x1 and 2x2 shapes; the 1x1 path has one
   accumulator and should show a much lower rate per unit if latency is the limit.
4. **Small m shapes are far from the ceiling.** At the two frame window the token count is small, so
   the weight stream dominates and the loop runs out of tokens. *Test*: the flops per cycle of the
   same weight shape at T=2 against T=8 in the profile log.
5. **The dispatch and VTCM setup per op matters at 166 ops per forward.** *Test*: the difference
   between the sum of the profile op microseconds and the measured forward time; the W7 split timing
   already bounds it near 4.4 ms of host dispatch per forward, so this is expected to be small.
6. **The tail row and the odd token count.** `hvx_mm_2d` falls back to 2x1 for the last token row
   and to 1x1 for the last output row. *Test*: shapes with odd `m` or `n` that is not a multiple of
   the thread count will show a lower rate than the same shape rounded up.

## Task B: not started

The prototype (the 4x2 or 4x4 tile, or a deeper unroll, whichever A.1 names as the dominant shape)
needs the measured rates first, and the A/B needs the device. `oasis-htp/phase08-gemm/scripts/run-ab.sh`
is written: it pushes two binaries built in the same tree, runs the numeric parity case T8 under the
frozen gates for both, then interleaves the two arms twice over the seven windows and prints the per
window ratio, the memory and the clock trace.

The isolation rule is kept in the plan: the change would be a new kernel selected for the Oasis f32
path, not a change to the shared quantized kernels that the 27B, Inkling2 and zenz arms run.

## The blocker

The device is gone. `192.168.55.28:5555` answers ping at 3 ms but refuses TCP, `adb connect` times
out, `adb devices` shows no USB transport either, and mdns discovers nothing. It left in the middle
of the W7.1 run at 17:25:38 and has not come back. Every measurement of this phase needs it, so the
phase stops here with the kernel analysis complete and the device work pending.

The last gate status of the project, from the W7.1 attempt that was running when the device
disappeared:

```
== NPU gate status 2026-12-16 17:18:16 ==
lock:   HELD project=oasis pid=23129 since=2026-12-16 17:17:43 age=0s src=heartbeat
token:  oasis pid=23129 at=2026-12-16 17:17:43
mem:    MemAvailable=9 GB (10198880 kB)
```

That hold ended with the wrapper, and its lock was released with `gate release --yes` at 17:27:35
after the holder pid was confirmed dead.

## To resume

1. With the device back on adb: `OUT_DIR=/d/tmp/oasis-w8 bash /d/npu-gate/gate.sh with --project
   oasis --min-mem 2 -- bash oasis-htp/phase08-gemm/scripts/run-profile.sh`, about 10 minutes.
2. `python oasis-htp/phase08-gemm/scripts/sum-profile.py /d/tmp/oasis-w8/w8-b1.log --csv ...`, then
   pick the dominant shape and the hypothesis that the numbers support.
3. Build the prototype in `D:/tmp/oasis-w8/build-android` twice (baseline and prototype), then
   `BIN_A=... BIN_B=... bash /d/npu-gate/gate.sh with --project oasis --min-mem 2 -- bash
   oasis-htp/phase08-gemm/scripts/run-ab.sh`.
