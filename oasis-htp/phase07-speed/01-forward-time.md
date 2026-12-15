# W7: where the forward time goes, and one change that pays

W6 closed with the f32 DiT on the DSP at 62.5 minutes for the eight frame rollout. This phase asks
where that time goes and whether the placement can be made faster without leaving the f32 arm.

Result: the forward at the eight frame window is **69 percent DSP matmul and 31 percent host side**,
and the two engines do not overlap. Giving the DSP the elementwise ops as well (the obvious way to
remove the 333 backend switches) is **3.0 times slower**, because the DSP elementwise path runs at
about 640 MB/s where eight CPU cores run at about 10 GB/s. The one change that pays is to put the
activations in the HTP shared memory buffer, which removes the copies at every switch:
**1.14x at the eight frame window** and 1.10 to 1.15x at two frames. The pixels move by 130.8 dB
against the f32 arm, that is max abs 3.1e-05, so the frame hashes change even though nothing visible
does.

Measured on NX741J (Snapdragon 8 Elite Gen 5, HTP v81), gate project `oasis`, 2026-12-16 04:43 to
06:45. Every number below is one gate hold; the gate status of the last hold is in the section
`Gate status` at the end.

The logs behind every table are in `artifacts/`: `ab-copies.txt` and `ab-shared.txt` are the two
frame A/B, `cpu-only.txt` and `shared-windows.txt` are the two engine arms, `plan-all.txt` and
`plan-no-views.txt` are the negative results, `crash-trace.txt` is the split trace of the crash,
`final8.txt` and `final8-clock.txt` are the production run.

## What the phase adds

- `GGML_OASIS_HTP_PLAN`: an op class mask for the DSP plan. 0 is the matmul only plan of W3 to W6,
  so the W6 numbers and hashes still reproduce; a mask gives the DSP one op class more.
- `GGML_OASIS_HTP_SHARED`: the activations live in the HTP shared memory buffer type, which the DSP
  reads and writes in place, so a backend switch needs no copy.
- `GGML_SCHED_SPLIT_TRACE`: the scheduler prints each split before it runs. Added because the plan
  crashed without a message and the split number was the only way to find it.
- `GGML_OASIS_PLAN_DUMP`: the graph op histogram, printable on the host without a device.

## The budget, measured

The device side of the same graph is easy to get: run it with the DSP off. Both arms are the same
binary, one denoise step per window, so every window length appears.

| window T | cpu only ms/forward | dsp matmul ms/forward |
|---|---|---|
| 2 | 2953.7 | 1577.6 |
| 4 | 6257.1 | 3072.3 |
| 6 | 8608.1 | 4644.5 |
| 8 | 11497.2 | 6059.3 |

The DSP arm is the shared memory arm of the last section. At T=8 the whole graph on the CPU costs
11.5 s and on the DSP 6.06 s, a 1.9x gain rather than the 4x the split count suggests. The reason is
accounting: at T=2 the CPU arm was 83.5 percent matmul (W3), so at T=8 the matmul is about 9.6 s of
the 11.5 s. The offload replaces those 9.6 s with about 4.2 s of DSP gemm and leaves the other 1.9 s
of host work in place, and 11.5 minus 5.4 is 6.1 s, which is the measured DSP arm.

Two more facts fix the shape of the problem:

- `GGML_SCHED_SPLIT_TIMING=1` at T=8 prints 166 DSP splits and 167 host splits. The DSP splits take
  **4.4 ms of host time in total** because the dispatch is asynchronous; the wait appears in the
  host split that follows, which is why the host sums to 4.6 s of the 6.06 s forward.
- The two engines do not overlap. Matmul k+1 needs the host chain that follows matmul k, and that
  chain needs matmul k's output, so the forward is a strict alternation and the times add.

So at T=8, about 4.2 s is the DSP gemm and about 1.9 s is the host side. Any further gain has to
come from one of those two numbers.

## The obvious plan is a negative result

If 31 percent of the forward is the host switching back and forth, the obvious move is to give the
DSP the elementwise ops too, so a block is one dispatch. The mask made that a two line change, and
the scheduler went from 333 runs to 65. It is three times slower.

| arm | runs | nodes on dsp | T=2 100 steps ms/forward | pixels vs f32 arm |
|---|---|---|---|---|
| matmul only (W6) | 333 | 166 | 1714.1 | reference |
| every accepted node | 65 | 1286 | 5147.0 | 130.8 dB |

The reason is throughput, not overhead. With the elementwise work on the DSP the host goes idle:
`cpu/forward` falls from 12107 to 5905 ms, and the wall time grows by 3.4 s. The elementwise work is
about 2.5 GB of traffic per forward at T=2, so the DSP moves it at roughly 640 MB/s while the eight
CPU threads move the same bytes at roughly 10 GB/s. The DSP is a matmul engine on this part and
nothing else.

That arm is also numerically sound, 130.8 dB and SSIM 1.0000000 against the f32 arm, so the result
is about speed only.

### The crash that had to be fixed first

The first plan run died with SIGSEGV inside the first split, no message. The split trace showed the
split was the patch embed group, and bisecting the op classes showed that every mask died except
the ones without bit 7, which is where the view ops live.

The cause is in the scheduler contract, not in a kernel: a view tensor must report the backend of
its source. The placement loop set every node it saw, views included, to the DSP, so the scheduler
read a view of a host tensor as a device tensor and skipped the copy that the matmul needed. The fix
is to place a view where its source is, and the plan then ran with exactly the 32 attention nodes
left on the host. The matmul only plan keeps the views on the host, which is where it always put
them, so its output is unchanged.

## The change that pays: shared activations

The HTP device exposes a host buffer type (`ggml_backend_dev_host_buffer_type`) whose memory is
mapped into both the host and the DSP. Handing that buffer type to the scheduler for both backends
means an activation needs no copy when the split changes; only the weights stay in DSP memory, where
they belong.

| run | T=2 100 steps | T=8 (one step) | splits |
|---|---|---|---|
| f32 arm, copies | 1714.1 | 6905.8 | 333 |
| f32 arm, shared activations | 1554.5 | 6059.3 | 333 |

The gain grows with the window because the copies scale with the token count: 1.10x at T=2 and
1.14x at T=8. The split count does not change, so the scheduling is untouched; only the byte
movement goes away.

Numerically the arm is not bit identical to the f32 arm: 130.8 dB, max abs 3.1e-05, rms 2.9e-07,
SSIM 1.0000000 on frame f01, with frame f00 identical because no denoise step runs for it. The same
delta appears in the plan all arm, so it is the DSP gemm reading its input from a different
allocation, not a data path error. Frame hashes therefore change and the W6 `bit for bit` property
does not survive this arm; the W5 pixel axis would move from 124.610 dB to about 123.7 dB by adding
the two errors in quadrature, which is an estimate, not a measurement.

## Knobs that cost nothing

Two frames, forty steps, shared activations on, so every row is the same hold.

| arm | ms/forward | note |
|---|---|---|
| 8 threads | 1504.6 | default |
| 8 threads, `GGML_HEXAGON_OPPOLL=1` | 1485.1 | 1.3 percent, inside noise |
| 6 threads | 1512.9 | worse |
| 7 threads | 1513.6 | worse |
| 6 threads, poll | 1549.7 | worse |

`OASIS_THREADS=8` stays as the production value that W6 froze. Polling is a candidate for a repeat
measurement, not a decision.

## The production run

Eight frames, 100 denoise steps, f32 weights, matmul only plan, shared activations, 05:46 to 06:37
in one gate hold, `PASS: 0 failing steps`.

| frame | window T | W7 ms/forward | W6 ms/forward | ratio |
|---|---|---|---|---|
| f01 | 2 | 1538.3 | 1768.4 | 1.150 |
| f02 | 3 | 2628.7 | 3097.3 | 1.178 |
| f03 | 4 | 3487.1 | 4270.5 | 1.225 |
| f04 | 5 | 4393.6 | 5453.5 | 1.241 |
| f05 | 6 | 5291.0 | 6588.4 | 1.245 |
| f06 | 7 | 6145.5 | 7639.3 | 1.243 |
| f07 | 8 | 6924.2 | 8657.1 | 1.250 |

The DiT part of the rollout is **3040.8 s, 50.7 minutes**, against 3747.4 s and 62.5 minutes in W6,
so the whole rollout is **1.23x** faster with the eight frame peak at 1.25x. The gain grows with the
window because it removes copies, and the copies grow with the token count.

The frame hashes change, as expected from the 130.8 dB delta:

| frame | W7 | W6 | 8 bit PSNR against W6 |
|---|---|---|---|
| f00 | `200c66cd3d51a26ffa853d44ab2e0efa` | `200c66cd3d51a26ffa853d44ab2e0efa` | identical |
| f01 | `e06f7ff6828e869edbfb879b70609371` | `61a20df96f6a6ca65938521c9721856a` | 91.61 |
| f02 | `4bb9cf7872c52303967d53725ef438b7` | `99ce07f963a41ddb51b62931ec93938d` | 90.84 |
| f03 | `40cfb8aaa961429af9f0531a9ecc749a` | `77a155c010718d93545bf600f1f6bb0c` | 89.81 |
| f04 | `b43709bf3f6b65e451a900ac1cf6a0a1` | `fa392a2079867d201b3424baf695f681` | 80.65 |
| f05 | `91c2d223a3067c37dd87e85533897443` | `2307dd023ea26f9d0469a613615d7467` | 79.67 |
| f06 | `728b497d462e33b7afc29cad53bdc062` | `7c2bdf9a256de486688a6243b0164cc7` | 79.99 |
| f07 | `74a1ba35c5d7212c4fdd7c91d7b0377f` | `a42deaa7c6e7372bd0f345c174cbb04d` | 78.51 |

The 8 bit column is my PNG against the W6 artifact PNG, and its ceiling is one quantization step:
every frame differs by at most 1/255 and most pixels do not differ at all. So the divergence does
not grow over the rollout, it stays at the last bit. In float, f01 is 3.1e-05 max abs.

The per frame pixel rows against the reference dump also agree with W6 to every printed digit:
f00 `0.096032 0.806379 11.684`, f01 `0.125851 0.832000 11.889`, f02 `0.175527 0.702615 12.207`.

### Memory and clock, this run

| quantity | value |
|---|---|
| MemAvailable minimum, 716 samples | 3.94 GB |
| MemAvailable at start | 7.79 GB |
| CLI VmSwap maximum | 3200 kB |
| mWakefulness | Awake in all 716 samples |
| cpu0 / cpu6 / cpu7 clock | 1113 / 768 / 768 MHz, the same as the W6 run |
| reboot | none, the same boot as W6 |

## What is left

Ranked by what the measurements say, not by what looks easy.

1. The f32 gemm on the DSP runs at 326 to 400 GFLOPS. Eight HVX units at 1.67 GHz are about 855
   GFLOPS of f32 peak, so the kernel is at 40 to 47 percent. This is 69 percent of the forward, so
   the largest single lever left is the kernel, and it belongs in a phase of its own.
2. The host side is about 1.9 s at T=8 and is already the fast engine; a third of it is the gelu
   chain, nine nodes over an 18.9 MB tensor, which cannot be shortened without changing the
   arithmetic.
3. The quantized arms of W5 are still the only way to a 2x, and W5 closed them out at 39 to 56 dB
   against the f32 arm.

## Adopted, and what it costs

The shared activation buffer is adopted for this branch and stays behind
`GGML_OASIS_HTP_SHARED=1` so the W6 path and its hashes still exist. The reason to adopt is that the
1.23x is free: same graphs, same kernels, same node placement, only the buffer type changes. The
cost is that the W6 `bit for bit` property does not hold for this arm; the divergence is one
quantization step and does not grow over eight frames.

It is not switched on in the Box app, because the app's verification claim is the hash equality of
W6. Turning it on there is an owner decision: the app would run the same 1.23x faster and the eight
frames would differ by one 8 bit step.

## Gate status

```
$ bash /d/npu-gate/gate.sh status
== NPU gate status 2026-12-16 06:38:20 ==
lock:   free
token:  (none)
mem:    MemAvailable=6 GB (7296268 kB)
```
