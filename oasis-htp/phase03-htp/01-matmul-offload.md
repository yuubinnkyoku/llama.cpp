# W3: DiT matmul on the HTP

Status: done, negative result. Task A gives a trustworthy CPU breakdown, task B shows the HTP
matmul path is numerically equivalent and 1.5 to 2.1 times slower per frame, and the same
numbers close task C. What the phase learned is that one op per switch cannot pay on a 1949
node graph.

## What this phase adds

| piece | where |
|---|---|
| per op wall time in the CPU backend, `GGML_CPU_OP_TIMING=N` | `ggml/src/ggml-cpu/ggml-cpu.c` |
| `--op-profile` turns that instrument on | `tools/oasis/oasis-cli.cpp` |
| HTP matmul gate, `GGML_OASIS_HTP_MM=1` | `tools/oasis/oasis-model.cpp`, `oasis-dit.cpp` |
| HTP cross build with the skel | `oasis-htp/phase03-htp/scripts/build-android-htp.sh` |
| device runs | `run-a-profile.sh`, `run-b1-stage.sh`, `run-b2-ab.sh` |

## Task A: where the CPU time goes

### The instrument, first attempt and why it was wrong

The first version ran one graph node at a time through `ggml_backend_graph_compute`. On the host
it gave sane numbers. On the phone it gave 9.7 s per forward against 3.0 s for the plain run.
Two reasons, both inside the backend:

- `ggml_graph_compute` builds a disposable thread pool when the backend holds none, so a one
  node graph pays for the pool per node: about 4 ms on the phone, at 1 thread and at 8 threads
  alike. On x86 the same cost is about 0.1 ms, which is why the host run looked clean.
- a one node graph cannot run `ggml_cpu_try_fuse_ops`, so RMS_NORM + MUL stayed unfused.

The error was measured, not guessed: profile 24.5 / 24.7 s against plain 16.7 s per forward at 1
thread, 9.70 / 9.76 s against 2.98 / 3.00 s at 8 threads, A/B pairs inside one gate call.

### The instrument that is kept

`GGML_CPU_OP_TIMING=N` times each node inside the compute loop on thread 0, span including the
barrier, and prints a per op table every N graphs. The graph keeps its fusion, its pool and its
thread count, so the printed total is the graph time: 3795.8 ms against a 3798.4 ms window at 8
threads, and the same agreement at 1 thread. `--op-profile` only sets the env var.

DiT, real weights, f32, one production frame (T=2), mean over the forwards of one run:

| op | calls | 8 threads, ms | share | 1 thread, ms | share |
|---|---|---|---|---|---|
| MUL_MAT | 230 | 3169.9 | 83.5% | 23127.5 | 90.9% |
| UNARY (GELU) | 66 | 232.2 | 6.1% | 1152.6 | 4.5% |
| ADD | 457 | 142.2 | 3.7% | 338.2 | 1.3% |
| MUL | 353 | 123.2 | 3.2% | 346.5 | 1.4% |
| FLASH_ATTN_EXT | 32 | 80.1 | 2.1% | 427.0 | 1.7% |
| NORM | 65 | 18.9 | 0.5% | 19.1 | 0.1% |
| SCALE | 96 | 17.2 | 0.5% | 19.6 | 0.1% |
| CONCAT | 3 | 10.6 | 0.3% | 0.1 | 0.0% |
| CONT | 16 | 1.4 | 0.0% | 1.6 | 0.0% |
| total | | 3795.8 | | 25432.2 | |

VAE decode, same weights, one frame:

| op | calls | 8 threads, ms | share | 1 thread, ms | share |
|---|---|---|---|---|---|
| MUL_MAT | 74 | 2445.1 | 81.9% | 19960.4 | 86.7% |
| FLASH_ATTN_EXT | 12 | 252.2 | 8.4% | 1735.9 | 7.5% |
| UNARY | 12 | 159.1 | 5.3% | 984.2 | 4.3% |
| ADD | 123 | 62.8 | 2.1% | 149.4 | 0.6% |
| MUL | 73 | 53.5 | 1.8% | 181.4 | 0.8% |
| NORM | 25 | 13.6 | 0.5% | 21.3 | 0.1% |
| total | | 2986.4 | | 23032.8 | |

Two runs of the same script earlier in the day, with the screen dozing and cpu0 clamped to
883 MHz, gave the same conclusion with larger numbers (MUL_MAT 58.6% of 26819.0 ms at 8 threads,
90.9% of 49656.1 ms at 1 thread). Matmul is the only class worth offloading first. Attention is
2.1 to 8.4% and cannot pay for a kernel.

The host is not part of this table. The machine carried 97% CPU of unrelated browser work all
afternoon, so a host run measures the browser.

## Task B: the matmul gate

`GGML_OASIS_HTP_MM=1` inits the HTP backend, puts the DiT weight buffer on it, builds the
scheduler as `{HTP, CPU}`, and gives every node an explicit backend. Without the explicit
assignment the scheduler expands one HTP node to every neighbour the HTP backend supports, which
offloads far more than one op class.

A matmul whose `K` is below 16 stays on the CPU. That rule is not cosmetic: the graph rotates
the attention tensors with a 2x2 matrix (64 matmuls per forward), the DSP runs a 2x2 matmul as a
full gemm, and those 64 calls took 3423 ms of the 4402 ms DSP time.

### What the DSP reports

T02 forward, `GGML_HEXAGON_PROFILE=1`:

| group | calls | DSP ms |
|---|---|---|
| real matmuls, 166 offloaded | 166 | 978 |
| 2x2 rope rotation, before the rule | 64 | 3423 |

Per block on the DSP: qkv 8.0 ms, to_out 2.7 ms, fc1 10.5 ms, fc2 9.0 ms at a 2112 MHz DSP
clock. `HTP0 hwinfo: threads 8, hvx 8, hmx 1, vtcm 8 MB`. The f32 path uses `hvx-tiled`
kernels; no f16 conversion showed up in the op lines.

### Buffers and memory

- HTP weight buffers: 1059061760 + 1059061760 + 316669952 = 2.43 GB, all `pinned 0`.
- op queue shm 43.6 MB, one 2 MB buffer, op batching vmem 3.31 GB.
- MemAvailable during the 100 step A/B: min 6.06 GB. Peak RSS 3.31 GB, VmSwap 3.2 MB.
- rpcmem has no counter on this kernel: `/proc/meminfo` has no `rpc`/`ion`/`dmabuf` line and
  `dumpsys meminfo` does not separate it. The backend's own buffer accounting above, plus the
  MemAvailable trace, are the record.

### Numerics

T02 forward, f32 weights, 166 HTP matmuls, gates f32 rel 3e-4 / cos 0.999999:

| tensor | max_abs | rel | cos |
|---|---|---|---|
| blocks.05 | 1.259e-04 | 2.350e-06 | 1.00000000 |
| blocks.15 | 2.289e-04 | 1.051e-06 | 1.00000000 |
| final_layer | 9.805e-06 | 3.330e-06 | 1.00000000 |
| v (unpatchified) | 9.805e-06 | 3.330e-06 | 1.00000000 |

PASS, 0 failing tensors, three orders inside the gate. The same numbers came out with all 230
matmuls on the HTP, so the rotation rule is numerically neutral here.

100 step pixel check against the f32 reference frame: PSNR 124.610 dB on the HTP arm against
124.421 dB on the CPU arm. Both arms match the reference; the HTP arm is not behind.

### A/B/A/B at production shape, 100 steps per frame, 8 threads

| run | gate | ms per forward | frame, s | PSNR f01 |
|---|---|---|---|---|
| a1 | 0 | 2718.1 | 271.8 | 124.421 |
| b1 | 1 | 4796.6 | 479.7 | 124.610 |
| b2 | 1 | 4661.3 | 466.1 | 124.610 |
| a2 | 0 | 3714.9 | 371.5 | 124.421 |

The CPU arm drifts 37% across the window (2718 to 3715 ms, the phone heats), so the pair average
is the fair figure: 3217 ms for the CPU against 4729 ms for the HTP, 1.47 times slower. Frame
hashes: a1 = a2, b1 = b2, so each arm is self consistent across the two runs.

### A/B/A/B at 8 steps, for the split budget

| run | gate | ms per forward | of which DSP kernels | of which host and dispatch |
|---|---|---|---|---|
| a1 | 0 | 1857.7 | - | - |
| b1 | 1 | 4403.7 | 978 | 3426 |
| b2 | 1 | 4350.8 | 978 | 3373 |
| a2 | 0 | 2398.4 | - | - |

CPU pair average 2128 ms, HTP pair average 4377 ms, 2.06 times slower. With all 230 matmuls
instead of 166 the same test gives 2408 / 9378 / 9338 / 2408 ms, so the rotation rule takes the
HTP arm from 9.36 s to 4.38 s and it still loses.

The host and dispatch part is 231 CPU segments and 166 HTP dispatches per forward, about 21 ms
per switch, against a CPU that runs the whole frame in 2.1 s. Even a free DSP kernel would not
cover that.

## Task C: HVX flash attention

Closed without a run. `FLASH_ATTN_EXT` is 2.1% of the frame at 8 threads and 1.7% of the single
thread work, and the HTP FA kernel accepts `v` in f16 or q8_0 only while Oasis keeps the
attention tensors f32. Converting to f16 would leave the f32 gate that task B meets, to chase at
most 2.1%, and 32 switches alone cost 0.67 s, more than the whole class.

## What would have to change for the HTP to win

- the offload unit has to be a whole block (qkv + attention + mlp in one switch), so 1 switch
  covers about 12 ops instead of 1, or
- dispatches have to be pipelined: submit HTP op N+1 while the CPU runs the ops between them, so
  the 21 ms is hidden instead of paid, or
- the graph has to be restructured so blocks of the same kind run together, which changes the
  numerics and is a W4 decision.

## Build and install

```bash
BUILD_DIR=D:/tmp/oasis-w3-clean/build-w3-android bash oasis-htp/phase03-htp/scripts/build-android-htp.sh
```

Ninja build from a clean worktree at `4453d9a1f`, no local changes, HTP on, OpenCL and OpenMP
off, static, skel built by the `htp-v81` target. Deployed as `/data/local/tmp/oasis/htp/llama-oasis`
(md5 `8ee8232c`) with `libggml-htp-v81.so` (md5 `05240d4d`) beside it and `ADSP_LIBRARY_PATH` set
to that directory. Task A uses the CPU build of the same tree (md5 `faa104ac`).

## Measurements

Every device run went through `bash /d/npu-gate/gate.sh with --project oasis --min-mem 6`, one
gate call per script, model load to process cleanup. The gate status printed at the end of each
call shows `project=oasis` holding and releasing the lock, with 10 GB MemAvailable at the end.
Gate output for the runs: 18:27:33, 18:38:15, 19:25:23, 19:30:xx.

Two device traps cost time here and are worth keeping:

- `svc power stayon usb` did not hold the screen awake over the TCP transport. The phone dozed,
  clamped cpu0 to 883 MHz and then to 384 MHz, and the same binary measured 27 s per forward
  instead of 2.4 s. `svc power stayon true` plus a wake before every run fixed it, and every
  script now does that and prints `mWakefulness`.
- a `$z` inside a double quoted adb command expands on the host, and `set -u` aborts the run. It
  is escaped now.

## Not done

- whole block offload, which the numbers above argue for over per op offload
- pipelined dispatch, likewise
