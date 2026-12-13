# W4: what one switch costs

Status: done, positive. The 21 ms per switch that W3 measured was not a switch. One HTP dispatch
costs 0.09 ms of host time and 5.9 ms of DSP kernel. What cost 14 ms was the CPU side of the
split: ggml-cpu builds and frees a thread pool for every small graph that has none, and the Oasis
CLI never set one. With one pool for the process the HTP arm runs a 100 step frame in 176 to 213
s against 349 to 486 s for the CPU arm, so the matmul offload that W3 closed as a negative result
wins by about 2 times.

## What this phase adds

| piece | where |
|---|---|
| `--htp-sweep`: one matmul per dispatch, by shape, by idle gap, plus the CPU pool pair | `tools/oasis/oasis-htp-sweep.cpp` |
| `GGML_OASIS_CPU_POOL=1`: one thread pool for the process | `tools/oasis/oasis-model.cpp` |
| split summary of a run | `scripts/sum-a1.py` |
| device runs | `scripts/run-a1-anatomy.sh`, `run-a2-pool-ab.sh`, `run-a3-sweep2.sh`, `run-b1-prod-ab.sh`, `run-cleanup.sh` |

No ggml source changed. The driver and the fix are both inside the Oasis tool, so the shared 27B
and Inkling2 paths are untouched.

## Task A: where the 21 ms goes

### Two kinds of switch, and W3 measured neither

W3 took the frame time, removed the DSP kernel time, and called the rest "host and dispatch":
3426 ms over 166 dispatches. The split timing separates that rest into the HTP splits, which only
enqueue and submit, and the CPU splits, which compute every node that stayed on the CPU. 4 steps,
2 frames, real weights, 8 threads, W3 binary (`8ee8232c`), one session, runs b1 and b2:

| run | arm | ms/forward | CPU splits | HTP splits | DSP kernel |
|---|---|---|---|---|---|
| a1 | CPU only | 2455.5 | 2455.5 (1 split, 1949 nodes) | - | - |
| b1 | HTP matmul | 4228.2 | 4212.6 (167 splits) | 15.3 (166 splits) | 983.7 |
| b2 | HTP matmul | 4196.2 | 4172.1 (167 splits) | 23.8 (166 splits) | 982.7 |

- one HTP dispatch, from op batch build to `dspqueue_write` return, is **0.09 to 0.14 ms**
  (median 39 to 49 us, max 6 to 7 ms for the first one of a frame)
- one DSP matmul kernel is **5.9 ms** (984 ms / 166), against 9.4 ms for the same class on the CPU
  (2160 ms / 230)
- the wait for the DSP is not in the HTP split: the scheduler submits and moves on, and the next
  CPU split blocks when it copies the output. That is why the HTP splits add up to 24 ms while
  the DSP runs for 984 ms, and why wall = CPU splits + HTP splits exactly

So the 166 dispatches cost 24 ms per frame. The 4212 ms sits in the 167 CPU segments.

### The CPU segment cost is the thread pool

Same nodes, two shapes of graph. One CPU graph of 1949 nodes against 167 graphs of the nodes that
stayed, per call, same run pair:

| op | calls | one graph, us/call | 167 graphs, us/call | ratio |
|---|---|---|---|---|
| UNARY (GELU) | 66 | 2022.3 | 2292.4 | 1.13 |
| FLASH_ATTN_EXT | 32 | 1465.6 | 1330.5 | 0.91 |
| CONCAT | 3 | 4158.3 | 4033.3 | 0.97 |
| ADD | 457 | 103.2 | 2929.0 | 28.4 |
| MUL | 353 | 131.6 | 2528.9 | 19.2 |
| NORM | 65 | 70.8 | 1728.1 | 24.4 |
| SCALE | 96 | 29.7 | 1067.4 | 36.0 |

The long ops are unchanged: a 1.5 ms attention or a 4 ms concat hides the fixed cost. The short
ones, 30 to 130 us in a big graph, pay it in full. `ggml_graph_compute` takes a disposable path
when `cplan->threadpool` is NULL, which builds and frees a pool per graph, and the Oasis CLI
never gave the CPU backend a pool. The sweep measures that directly, one node ADD of 1 MB, same
binary, 8 threads:

| pool | us per graph compute |
|---|---|
| disposable (default) | 22930, 15080, 3025, 19429, 17734, 6042, 5479, 3199 |
| one pool for the process | 1826, 4278, 4594, 4005, 5964, 44, 21, 21 |

A second run of the same pair gave 906 to 16865 us against 1506 to 4089 us, so the pooled side is
not always down at 21 us: it depends on whether the workers are still spinning. The model A/B
below is the reliable measurement, this pair only shows where the time goes.

`GGML_OASIS_CPU_POOL=1` removes the cost. On the real graph the whole difference is:

| component | pool off (b1) | pool on (b3) |
|---|---|---|
| DSP matmul kernels | 983.7 ms | 988.6 ms |
| HTP dispatch, host | 21.2 ms | 23.8 ms |
| CPU segments | 2899.3 ms | 584.9 ms |
| frame | 3904.2 ms | 1597.3 ms |

CPU segments are the frame minus the DSP kernel and the HTP splits. 167 of them, so 17.4 ms each
without a pool and 3.5 ms each with one. The remainder is the node work that has to run somewhere.

### Task A2: why 27B paid 0.5 ms per boundary

Phase 75 of the 27B project measured 652 splits per decode step, 327.5 ms of boundary sync, which
is 0.50 ms per split, and 317 ms per decode step at 8 threads. Two differences explain the 28x
against the 13.8 ms here:

- `llama_context::graph_compute` sets a thread pool on the CPU backend before every graph
  (`src/llama-context.cpp`, the `ggml_backend_cpu_set_threadpool` lookup). The Oasis CLI did not,
  so every one of its 167 CPU segments built and freed a pool. A llama graph of a few nodes costs
  what a graph with a warm pool costs, 0.3 to 0.5 ms.
- the second difference is not a cost at all: 27B offloads a small part of the graph (HTP compute
  18.9 ms per step), so it sends few batches, while Oasis sends 166. Both are cheap per batch
  (0.09 to 0.14 ms here, and 27B never showed a dispatch cost of its own), so there is no 50x
  dispatch gap to find. The gap was the pool, plus W3 counting the CPU segments as dispatch.

The parked DSP hypothesis is dead, and the sweep is what kills it: same dispatch, idle gap in
front of it varied from 0 to 50 ms, 1024x1024x128 matmul, median compute time 406.5, 327.0,
411.3, 425.4, 505.3, 469.0, 518.9 us. A gap from 2 to 50 ms moves the dispatch by at most 0.1 ms,
so the DSP wake, VTCM acquire and reply path are not a term to optimise.

### Task A3: the switch cost does not follow the tensor size

Same driver, no gap, median of 8 dispatches, f32 in HTP memory:

| case | k | m | n | in, KB | out, KB | compute, us |
|---|---|---|---|---|---|---|
| one_token | 1024 | 1024 | 1 | 4 | 4 | 213.4 |
| rope2 | 2 | 2 | 1024 | 8 | 8 | 504.8 |
| proj | 1024 | 1024 | 128 | 512 | 512 | 406.5 |
| qkv | 1024 | 3072 | 128 | 512 | 1536 | 547.4 |
| fc1 | 1024 | 4096 | 128 | 512 | 2048 | 549.9 |
| fc2 | 4096 | 1024 | 128 | 2048 | 512 | 502.2 |
| wide | 1024 | 4096 | 512 | 2048 | 8192 | 662.7 |

16 times the output bytes moves the dispatch by 256 us, and the stage copies stay inside 350 us
for 8 MB out. The cost is dominated by the kernel, which is the work, and the fixed part is the
0.1 ms batch build. A second run of the same cases is 15 to 20 percent slower across the board
(device warmer) and gives the same shape: no size dependent switch term to chase.

### Task A4: the 2x2 rotation was never the switch

W3 recorded 64 rotations at 53 ms each, 3423 ms of a 4402 ms DSP budget. Those numbers are DSP
`usec` values from `GGML_HEXAGON_PROFILE`, so they were kernel time from the start. The sweep
pins the layout down: a 2x2 matmul with contiguous 2-D operands and 294912 elements costs
**414.6 us** per dispatch, and the same op on the model's operand, a 4-D view with a 2 element
inner stride, costs **7625.2 us** per dispatch. 18 times, from the layout alone, and both are
kernel and staging, not switch: the switch is 0.1 ms.

The model's own 53 ms is still 7 times the strided sweep case, which the sweep cannot attribute
further without a per op trace of the real graph. It does not matter for the decision: the K>=16
rule keeps every rotation on the CPU, 64 calls, and the DSP number for them was a kernel path the
backend does not want to run.

## Task B: branch 1, the pool was the switch cost

The dominant term was removable, so this phase takes branch 1 and re-judges the same node level
offload.

### A/B/A/B at 4 steps

Same binary, same session, 60 s between runs, screen awake, clock trace attached:

| run | arm | pool | ms/forward | gate |
|---|---|---|---|---|
| a1 | CPU | - | 2634.2 | PASS |
| b1 | HTP | off | 3904.2 | PASS |
| b2 | HTP | off | 3986.5 | PASS |
| b3 | HTP | on | 1597.3 | PASS |
| b4 | HTP | on | 1533.3 | PASS |
| a2 | CPU | - | 2415.6 | PASS |

Pair means: CPU 2524.9, HTP pool off 3945.4, HTP pool on 1565.3. The pool is 2.52x on the HTP arm,
and the HTP arm is 1.61x faster than the CPU arm.

### Production shape, 100 steps per frame

Same structure, real weights, `--frame-ref` against the 100 step reference so the pixels are
checked too, all four runs inside one gate call:

| run | arm | pool | ms/forward | frame, s | PSNR f00 | PSNR f01 | gate |
|---|---|---|---|---|---|---|---|
| a1 | CPU | - | 3486.0 | 348.6 | 134.510 | 124.421 | PASS |
| b1 | HTP | on | 1768.0 | 176.8 | 134.510 | 124.610 | PASS |
| b2 | HTP | on | 2130.3 | 213.0 | 134.510 | 124.610 | PASS |
| a2 | CPU | - | 4885.8 | 488.6 | 134.510 | 124.421 | PASS |

Pair means: CPU 4185.9, HTP 1949.2, so the HTP arm is **2.15x faster** per frame. The CPU arm
drifts 40 percent across the window (3486 to 4886 ms) and the HTP arm 20 percent (1768 to 2130),
and the CPU pair brackets the HTP pair, so the pair averages are the fair figures. The win does
not depend on the drift: even the coolest CPU run is 1.97x slower than the first HTP run and
1.64x slower than the second. The split budget holds at production shape: HTP splits 15.4 and
18.5 ms per frame, which is 0.09 and 0.11 ms per dispatch.

The DiT window is the number above. Both arms decode two frames with the VAE on the CPU after
that, 2.9 s per frame in the CPU arm and 4.0 to 4.8 s in the HTP arm in these runs. The VAE graph
is a single large graph, so the pool does not explain the difference between arms, and this phase
does not touch it. It is a W5 item.

### Gate and self consistency

`PASS: 0 failing steps` in every run of this phase that ran the reference compare, eleven in all,
against the re-frozen f32 gate rel 3e-4 and cos 0.999999, per step, for every captured tensor.
Frame hashes: at 4 steps the four HTP runs are identical to each other and the two CPU runs
identical to each other; at 100 steps a1 = a2 (`243cb126`) and b1 = b2 (`6d5aa1ec`), with the HTP
pair differing from the CPU pair, which is the expected 3e-06 level difference after the VAE.

### Memory

MemAvailable 7.2 to 8.7 GB across the runs, `VmSwap 0` for the process in every sample, VmRSS
2.4 GB, and `procs 0` after each gate call. rpcmem has no counter on this kernel (W3 checked), so
the backend's own buffer accounting is the record: HTP weight buffers 2.43 GB, unchanged by this
phase.

## What this changes about W3

- The load bearing claim of the W3 report, "one switch costs about 21 ms", is wrong. The dispatch
  is 0.09 ms and the CPU segment is 17.4 ms without a pool and 3.5 ms with one, and the segment is
  the CLI's, not the backend's.
- The verdict follows: per op offload now pays, at production shape, by 2.15x. The statement in
  the W3 report that "one op per switch cannot pay on a 1949 node graph" is retracted.
- The Task C finding stands on the share (attention is 2.1 percent of the frame) but not on its
  stated reason: "32 switches alone cost 0.67 s" is wrong, 32 switches cost 4.5 ms.
- Numerics are unchanged: same gate values, same tensor agreement, same 124.610 dB on the HTP arm.

## Measurement traps

- A 100 step frame runs for minutes, and the screen dozes during it even with `svc power stayon
  true`. The doze clamps cpu0 from 1.79 GHz down to 883 and then 768 MHz, and the discarded run
  had not finished its first frame after 8 minutes, against 5.8 minutes for the same run at full
  clock. That run was stopped by hand at 20:01, its device process killed inside the gate at 20:10
  and the lock force released. Every script now sets the screen timeout to the maximum, sets
  `stay_on_while_plugged_in 7`, wakes the screen when it is not `Awake`, and runs a 10 sample
  preflight that aborts the run when the screen will not stay on.
- `--rollout` still requires `--dit-parity`, and the reference compare needs the run to be non
  smoke. A first attempt with `--smoke` and no VAE failed at argument check and cost a gate round.
- A run killed by hand leaves the gate token behind. The audit log records both force releases
  (`FORCE_RELEASE` at 19:46:33 and 20:10:27) and both were made after confirming the holder pid
  was gone.

## What the next phase starts from

A 100 step frame with the pool is 1768 ms per forward at the best run, made of DSP matmul kernels
984 ms (56 percent), CPU segments 585 ms (33 percent), HTP dispatch 24 ms (1.4 percent), and a
VAE decode of 4.3 s on top. So the dispatch is done as a target: the next lever is the matmul
kernel itself, either a cheaper numeric path (the 32x4 quantization assets are the W5 decision) or
the HMX f32 path, and after that the 585 ms of elementwise and norm work that stayed on the CPU.
The VAE is 2 percent of a frame at 100 steps, so it stays low priority; its decode in the HTP arm
measured 4.0 to 4.8 s against 2.9 s in the CPU arm, which is a W5 question of its own.

The Vulkan (Adreno) comparison is a W5 judgement item and was not run here. Quantization was not
run here either.

## Not done

- block level offload: no longer needed for the matmul path, the switch is 0.09 ms
- pipelined dispatch: same
- the VAE on the HTP, quantization and Vulkan: unchanged from W3
- the W3 report itself is left as written, with this correction recorded here

## Evidence

| file | content |
|---|---|
| `artifacts/a1-anatomy-summary.txt` | the three anatomy runs, split totals and op time per forward |
| `artifacts/a1-op-table.txt` | per op time, one graph against 167 graphs |
| `artifacts/a3-sweep-summary.txt` | both sweep runs, all cases and the CPU pool pair |
| `artifacts/a2-pool-ab-summary.txt` | 4 step A/B/A/B, per run split totals |
| `artifacts/b1-prod-ab-summary.txt` | production A/B/A/B, per run split totals |
| `artifacts/a1-clock.txt`, `a2-clock.txt`, `b1-clock.txt` | `scaling_cur_freq`, MemAvailable, wake state, RSS, swap, one line per second |
| `artifacts/gate-status.txt` | `gate status` after the last measurement, and the audit lines of this session |
