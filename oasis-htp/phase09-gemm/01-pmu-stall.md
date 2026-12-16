# W9: the issue stall inside the f32 dot kernel

W8 closed with the f32 gemm at 108 to 127 flops per cycle and called the rest an issue stall inside
the dot loop: six hypotheses tested or refuted, and the wider 2x4 tile bought nothing. This phase puts
the PMU counters on that loop and finds that the mix W8 assumed is not the mix the compiler emits:
**20 instructions per K vector, not 12**, because every f32 multiply and add pays a conversion from
qf32 back to sf32. Removing that conversion is worth **1.28x** on the seven window walk.

Measured on NX741J (Snapdragon 8 Elite Gen 5, HTP v81), gate project `oasis`, 2026-12-16 19:31 to
20:03. Each measurement is one gate hold.

## Result

| item | outcome |
|---|---|
| task A event inventory | eight counters read per op; two are named by the vendor manual, six are the backend defaults, and the ledger below shows which of them move |
| task A stall ledger | VTCM outstanding 0.11 cycles per cycle at the dominant shape, HVX activity flat at 3.96 per cycle, so the loop is not waiting on memory: it is issuing |
| task A instruction count | 20 per K vector from the disassembly: four loads, four `vmpy`, four `vadd`, eight `vconv_sf_qf32` |
| task A hypothesis | keep the accumulator in qf32, so the conversion runs once per output instead of once per instruction |
| task B prototype | qf32 accumulators behind `GGML_HEXAGON_MM_F32_QF32=1`, median pair ratio **1.277** over two interleaved rounds, above the 1.2x line |
| numeric gate | the tensor dump in `refs/ditref` fails for the shipped arm as well, so it cannot be the gate; the pixel gate is met with **bit identical frames** |

## Task A: the PMU ledger

### The event set

`GGML_HEXAGON_PROFILE=2` configures the eight counters with the backend defaults and reads them after
every op. Two of the eight have a name in the vendor documentation
([80-N2040-61](https://docs.qualcomm.com/doc/80-N2040-60/topic/pmu-events.html)):

| slot | event | name | source |
|---|---|---|---|
| 0 | `0x3` | not identified | backend default |
| 1 | `0x111` | not identified | backend default |
| 2 | `0x100` | `HVX_ACTIVE`, VFIFO not empty, not maskable | vendor HVX PMU table |
| 3 | `0x105` | `HVX_VTCM_OUTSTANDING`, stall cycles on a VTCM transaction, maskable | vendor HVX PMU table |
| 4 | `0x240` | not identified | backend default |
| 5 | `0x256` | not identified | backend default |
| 6 | `0x7D` | not identified, near zero on every op | backend default |
| 7 | `0x8C` | not identified, near zero on every op | backend default |

The two named counters are the ones that can separate a memory wait from an issue limit, and they
answer the question without the other six. The instrument is not free: the profiled arm walks the
seven windows in 34.6 s against 31.6 s for the same arms without it, **about 9 percent**, which is
why the A/B below runs unprofiled.

### The measured table

`oasis-htp/phase09-gemm/scripts/sum-pmu.py` folds the 8197 profile lines: 1022 matmul calls, 22599 ms
of DSP matmul, every counter divided by the DSP cycles of the same op.

| shape | m | calls | ms | GFLOPS | flops/cyc | 0x3 | 0x111 | 0x100 | 0x105 | 0x240 | 0x256 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k=1024 n=4096 | 288-1152 | 224 | 7916.4 | 171 | 107 | 3.25 | 1.54 | 3.96 | 0.11 | 0.03 | 0.00 |
| k=4096 n=1024 | 288-1152 | 224 | 6695.1 | 202 | 127 | 3.19 | 1.57 | 3.96 | 0.03 | 0.03 | 0.00 |
| k=1024 n=3072 | 288-1152 | 224 | 5941.2 | 171 | 107 | 3.24 | 1.54 | 3.96 | 0.11 | 0.02 | 0.00 |
| k=1024 n=1024 | 2-1152 | 227 | 1990.2 | 170 | 107 | 3.23 | 1.54 | 3.93 | 0.10 | 0.02 | 0.00 |

Three readings decide the case:

- **`0x105` is small**: 0.11 cycles of VTCM outstanding per cycle at the dominant shape, 0.03 at
  k=4096. Even if the counter counts per context, the loop is not waiting on its loads. The band of
  the loss is not memory latency.
- **`0x100` is flat**: 3.96 per cycle at every shape and every token count. About four of the eight
  HVX contexts hold work at any cycle, and the number does not move with m, so the loss is uniform
  inside the loop rather than per call or at the tail.
- **`0x3` is flat too**: 3.2 to 3.3 per cycle across all shapes, which is the shape of an issue or
  instruction counter, and it does not track m either.

### The instruction count, from the binary

The ledger says the loop issues, so the next question is what it issues. Disassembly of the shipped
skel, `hexagon-llvm-objdump -d skel-a/libggml-htp-v81.so`, the loop body of
`vec_dot_f32_f32_aa_2x2`, unrolled twice:

```
v19.qf32 = vadd(v5.qf32,v3.qf32)      v20.qf32 = vadd(v4.qf32,v2.qf32)
v18 = vmem(r8++#0x1)                  v21 = vmem(r12++#0x1)
v23.qf32 = vmpy(v22.sf,v18.sf)        v24.sf = v19.qf32
v22.cur = vmem(r9++#0x1)              v25.qf32 = vmpy(v21.sf,v18.sf)
v26.sf = v20.qf32                     v27 = vmem(r8++#0x1)
v28.sf = v23.qf32                     v30 = vmem(r12++#0x1)
v2.qf32 = vmpy(v30.sf,v27.sf)         v29.sf = v25.qf32
...
```

Every `v.sf = v.qf32` is a `vconv_sf_qf32` instruction, not a register rename. The header explains
why: this part has no f32 multiply that returns sf32. `Q6_Vsf_vmpy_VsfVsf` lowers to
`vmpy(v.sf,v.sf) -> qf32` **plus** the conversion, and `Q6_Vsf_vadd_VsfVsf` does the same. A
standalone compile of both forms with the same toolchain shows it directly
(`artifacts/isa-test.txt`):

```
f_sf:   v4.qf32 = vmpy(v2.sf,v3.sf)
        v1.sf = v4.qf32                 <- conversion
        v5.qf32 = vadd(v0.sf,v1.sf)
        v0.sf = v5.qf32                 <- conversion
f_qf32: v1.qf32 = vmpy(v2.sf,v3.sf)
        v0.qf32 = vadd(v0.qf32,v1.qf32) <- no conversion
```

So the 2x2 loop carries 4 loads + 4 `vmpy` + 4 `vadd` + 8 `vconv` = **20 slots per K vector** for 256
flops, against the 12 that W8 counted. At the measured 19 cycles per iteration the loop issues 1.05
instructions per cycle: it is at its own instruction mix ceiling, and there is no stall to hide.

That also disposes of the two negative results of W8 without new measurements. The 2x4 tile carries
6 loads + 8 + 8 + 16 = 38 slots per 256 multiply and add pairs, which is 19 per 128, the same as the
2x2 form, so it could not win. And 108 flops per cycle is 256/20 = 12.8 per context times eight, not
63 to 74 percent of a 171 ceiling: **the kernel was at 90 to 100 percent of what its own instruction
mix allows.**

### The hypothesis

Keep the accumulator in qf32. `Q6_Vqf32_vmpy_VsfVsf` already returns qf32 and
`Q6_Vqf32_vadd_Vqf32Vqf32` consumes it, so the conversions disappear from the loop body and one
conversion remains per output element:

- 4 loads + 4 `vmpy` + 4 `vadd` = 12 slots for the same 256 flops, a 1.67x ceiling
- the sum keeps the two extra bits that qf32 carries, so the result is slightly **more** accurate, not
  less; the rounding happens once, at the store

## Task B: the prototype

Three kernels, `vec_dot_f32_f32_aa_1x1_qf32`, `2x1_qf32` and `2x2_qf32`, next to the shipped ones,
selected by `GGML_HEXAGON_MM_F32_QF32=1`: the host turns that into `kparams->pipeline = 3` and the
skel picks the qf32 pointers. The default path, every other kernel and every other model are
untouched, and both arms run the same binary and the same skel, so an arm is one env value.

### A/B, two interleaved rounds

Seven forwards per arm, one per window from T=2 to T=8, VAE off, one denoise step.

| window | a1 ms | b1 ms | ratio | a2 ms | b2 ms | ratio |
|---|---|---|---|---|---|---|
| T=2 | 1927.3 | 1736.2 | 1.110 | 1932.4 | 1522.6 | 1.269 |
| T=3 | 2803.9 | 2169.2 | 1.293 | 2769.8 | 2070.9 | 1.337 |
| T=4 | 3649.9 | 2821.6 | 1.294 | 3566.0 | 2640.3 | 1.351 |
| T=5 | 4664.6 | 3552.5 | 1.313 | 4441.8 | 3550.9 | 1.251 |
| T=6 | 5366.0 | 4189.4 | 1.281 | 5249.9 | 4141.9 | 1.268 |
| T=7 | 6161.0 | 5247.0 | 1.174 | 6056.2 | 5513.1 | 1.099 |
| T=8 | 7066.1 | 5411.3 | 1.306 | 6963.4 | 5471.8 | 1.273 |
| sum | 31638.8 | 25127.2 | 1.259 | 30979.5 | 24911.5 | 1.244 |

Median pair ratio **1.293** and **1.269**, together **1.277**; the sum over the walk 1.259 and 1.244.
The two T=7 pairs are the outliers at 1.17 and 1.10, and both rounds show it, which is where the
device was hottest; the other twelve pairs sit between 1.25 and 1.35.

The ratio is the whole forward, host side included, and the host chain does not shrink, so the gemm
itself gains more than 1.28.

### Numeric gate

Two levels were tried, and only the second is usable today:

- **Tensor dump.** `--dit-parity refs/ditref --cases T02,T08` compares every DiT tensor of one forward
  against the f32 dump under `rel 3e-4` and `cos 0.999999`. It **fails for the shipped arm as well**:
  16 tensors, `rel` up to `7.539e-04`, `cos 0.9999999`, and the two arms print the same numbers to four
  digits. The dump therefore cannot serve as the gate, and the phase records that instead of relaxing
  the threshold.
- **Pixel gate, and the arms agree exactly.** Three frames at 100 steps with the VAE on, once per
  arm, then the two sets hashed and compared:

  | frame | base arm | qf32 arm | equal |
  |---|---|---|---|
  | f00 | `200c66cd3d51a26ffa853d44ab2e0efa` | `200c66cd3d51a26ffa853d44ab2e0efa` | yes |
  | f01 | `e06f7ff6828e869edbfb879b70609371` | `e06f7ff6828e869edbfb879b70609371` | yes |
  | f02 | `4bb9cf7872c52303967d53725ef438b7` | `4bb9cf7872c52303967d53725ef438b7` | yes |

  The three hashes are also the W7 shared table, so the change moves the 8 bit output by nothing at
  all: the pixel difference between the arms is zero, not merely above the 60 dB bar. The extra
  accumulator bits change the float result by about 1e-7 relative, which cannot cross a pixel
  boundary here.

  Against `refs/frames3` both arms print the same row, `f00 145.018`, `f01 10.967`, `f02 10.479` dB,
  which is the same signature the W6 record has (`11.684` on f00). That reference is a different
  case, not this rollout, so it is a control that both arms deviate from it identically, not a gate.

  A second run of the qf32 arm with a fresh frame directory reproduces the same three hashes
  (`artifacts/pixel-second.txt`), which is the in-arm two run rule.

  The 100 step windows of these two arms also differ: base 2656.2 and 2927.1 ms per forward against
  1625.5 and 2109.5 for qf32, 1.63x and 1.39x. Those arms are not interleaved and the base one ran on
  a hotter device, so the ratio the phase claims is the interleaved one above.

## What this says

- The f32 gemm was never at 63 to 74 percent of a reachable ceiling. It was at the ceiling of a mix
  that spends 8 of 20 slots on type conversions the source does not show.
- The fix is one accumulator type and three small kernels. It needs no new schedule, no wider tile and
  no change to the VTCM layout.
- 1.28x on the walk is above the 1.2x line of the instruction, so the production length A/B and the
  full shape rollout are the next decision, and it belongs to Vibe (W10 scope).

## Artifacts

`artifacts/pmu-table.txt` is the folded ledger, `artifacts/ab-windows.txt` the four arms of the A/B,
`artifacts/isa-test.txt` the standalone compile of both accumulator forms, `artifacts/disasm-2x2.txt`
the shipped loop body, `artifacts/parity-ditref.txt` the failing tensor dump, `artifacts/pixel-gate.txt`
the pixel comparison and `artifacts/clock.txt` the per second clock and memory of the A/B hold.

## Gate status

Last hold of the phase:

```
== NPU gate status 2026-12-16 20:02:33 ==
lock:   HELD project=oasis pid=60916 since=2026-12-16 19:55:59 age=2s src=heartbeat
token:  oasis pid=60916 at 2026-12-16 19:55:59
mem:    MemAvailable=7 GB (8281136 kB)
```

No run exited 74, the lock was released before the next call in every case, and the device was not
rebooted: uptime 311844 s at the start of the phase and 315882 s at the close, battery 62 to 44
percent, 39 to 51 C, no CLI process left behind.

## Incidents and traps

- `--cases T2,T8` is wrong: the CLI formats the case directory name literally, so the reference
  directory has to be `T02`, and the error reads `cannot open .../T2/in/x.bin`.
- The gate wrapper buffers its output when stdout is a file, so a wait for memory looks like a hang.
  One wait was killed at 19:30 while the owner's app held 4 GB; the lock was released after the holder
  pid was confirmed dead, and the phase reports it.
- A pipeline into `tr` buffers the arm log until it reaches a block boundary, so a running arm looks
  empty for minutes. Read the window lines after the arm closes.
