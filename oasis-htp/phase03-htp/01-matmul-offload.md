# W3: DiT matmul on the HTP

Status: task A is measured on the host, task B is coded and built for the device. The device
runs are blocked: NX741J left the network at 14:50 on 2026-12-13 and has not answered since
(adb and tailscale both gone). The device half of every table below is filled in when it
returns.

## What this phase adds

| piece | where |
|---|---|
| per op CPU profile (`--op-profile`) | `tools/oasis/oasis-profile.cpp`, wall time per op type |
| frame wall and host residual in the rollout | `tools/oasis/oasis-cli.cpp` |
| per split host time (`GGML_SCHED_SPLIT_TIMING=N`) | `ggml/src/ggml-backend.cpp` |
| HTP matmul gate (`GGML_OASIS_HTP_MM=1`) | `tools/oasis/oasis-model.cpp`, `oasis-dit.cpp` |
| HTP cross build with the skel | `oasis-htp/phase03-htp/scripts/build-android-htp.sh` |

## Task A: where the CPU time goes

The profile runs one graph node at a time on the CPU backend. A node alone is a valid graph
because the node order is topological, and the CPU backend replans its work buffer per call,
so the kernel is the same one the normal path runs. The parity run passes with the instrument
on, so the profile does not change the numbers.

Host numbers, real weights, f32, 8 threads, one forward:

| graph | nodes | total ms | matmul | attention | norm | elementwise | copy |
|---|---|---|---|---|---|---|---|
| DiT T=2 | 1949 | 3648.8 | 66.8% | 1.2% | 0.5% | 31.2% | 0.2% |
| DiT T=4 | 1949 | 7731.6 | 68.8% | 1.4% | 0.5% | 29.0% | 0.2% |
| VAE encode | 278 | 1043.6 | 85.5% | 4.9% | 0.3% | 8.9% | 0.2% |
| VAE decode | 535 | 2020.9 | 86.6% | 4.9% | 0.4% | 8.0% | 0.0% |

Per op, DiT T=2: `MUL_MAT` 230 calls at 10.6 ms, `UNARY` (GELU) 66 calls at 10.1 ms, `MUL` 353
calls, `ADD` 457 calls, `FLASH_ATTN_EXT` 32 calls at 1.4 ms.

Two things follow, and they set the order of the work:

- matmul is the whole story, 67 to 69% of the DiT and 86% of the VAE, so it goes first.
- `FLASH_ATTN_EXT` is 1.2% of the DiT. Task C can only help if the kernel is far faster than
  its share suggests, and the HTP FA kernel refuses this graph anyway: `v` must be f16 or
  q8_0 and Oasis keeps the attention tensors f32. See `## Task C`.
- the host side of a rollout frame is 6.1 ms out of 7083.2 ms, so noise injection, layout
  copies and unpatchify are not a target.

Split boundary, CPU only path: 1 split, and the split time equals the forward wall (2916543 us
printed for a 2916.6 ms forward). There is no boundary cost before an accelerator joins the
graph. That is the baseline the HTP runs are compared against.

Trap found while trying to test the split path without the phone: two CPU backends cannot
stand in for a CPU plus HTP pair. Both CPU backends report the same buffer type, so the
scheduler upgrades every node to the higher priority backend and produces one split with all
1949 nodes. A two CPU backend run measures nothing; the first real split test needs the device.

Device numbers, 100 step frames, 8 threads: `<pending>`

## Task B: the matmul gate

`GGML_OASIS_HTP_MM=1` does three things:

- inits the HTP backend and puts the DiT weight buffer on it. A matmul whose weight stays on
  the CPU would upload the weight every step and measure the copy, not the kernel.
- builds the scheduler with `{HTP, CPU}`, CPU last because it is the lowest priority backend.
- gives every graph node an explicit backend after the graph is built: `MUL_MAT` to the HTP
  when the backend reports the op as supported, everything else to the CPU. Without the
  explicit assignment the scheduler expands one HTP node to every neighbour the HTP backend
  supports, which would offload a large part of the graph instead of one op class.

The DiT graph has 230 `MUL_MAT` nodes; the run prints how many the HTP backend accepts. The
VAE and the constants stay on the CPU. `--op-profile` refuses to run with more than one
backend because it can only time the CPU.

Numerics: the HTP matmul path reads the f32 weight rows and converts them to f16 inside the
DSP, and the activations are f16 as well, so this is an f16 class path and it is judged
against the f16 gates. It is not expected to meet the f32 gate.

## Build

Cross build script: `oasis-htp/phase03-htp/scripts/build-android-htp.sh`. Same NDK, cmake,
ninja and code flags as the W2 CPU build, with `GGML_HEXAGON=ON` and `GGML_OPENCL=OFF`, static
link, `GGML_BACKEND_DL=OFF`.

| item | value |
|---|---|
| source | worktree at `fcd146d4b`, no uncommitted changes |
| binary | 21189248 bytes, md5 `36f7f08605b48470633a2bea47277a9d` |
| skel | 1094792 bytes, md5 `05240d4d52ad79b23948c9f703c86b3d` |
| device layout | `/data/local/tmp/oasis/htp/{llama-oasis,libggml-htp-v81.so}` |

The skel is an ExternalProject, so `--target htp-v81` must be built as well as `llama-oasis`;
building the tool alone leaves no `libggml-htp-v81.so`. The device needs
`ADSP_LIBRARY_PATH` pointing at the directory that holds the skel.

Two build notes worth keeping: the qaic IDL compiler is a Windows binary and cannot read MSYS
paths, so the build directory must be passed as `D:/...` and not `/d/...`; and building inside
a worktree under `/d/tmp` works only with that conversion.

The same clean tree also builds for the host and passes the frozen f32 tensor gate on the real
weights: forward `v` max_abs 3.844e-05, rel 1.225e-05, every captured tensor ok. That is the
W2b number reproduced from the W3 branch, so the instrument and the gate did not disturb the
CPU path.

## Task C: attention

`ggml_hexagon_supported_flash_attn_ext` requires `src2` (v) to be f16 or q8_0 and the mask to
be f16. The Oasis graph keeps q, k and v in f32, so the backend refuses every FA node before
any shape check runs. Offloading attention therefore needs either an f16 cast at the graph
edge, which changes the numerics, or an f32 v path in the DSP kernel.

On the CPU the whole FA class is 1.2% of a DiT forward, and the boundary cost per offloaded
node is not free, so the expected gain is zero or negative. The measurement that would settle
it is the same A/B as task B with the FA nodes unblocked. Not run in W3.

## Reproduce

Host, task A:

```bash
OASIS_THREADS=8 ./build/bin/llama-oasis --model oasis-dit-f32.gguf --dit-parity ditref --cases T02 --op-profile
OASIS_THREADS=8 ./build/bin/llama-oasis --model oasis-dit-f32.gguf --vae oasis-vae-f32.gguf --vae-parity vaeref --op-profile
```

Host, split timing:

```bash
OASIS_THREADS=8 GGML_SCHED_SPLIT_TIMING=1 ./build/bin/llama-oasis --model ... --dit-parity ...
```

Device, task A and the HTP stage one: `oasis-htp/phase03-htp/scripts/run-a-profile.sh` and
`run-b1-stage.sh`, each wrapped in one `gate with` call.

## Resume

The phone left the network at 14:50 on 2026-12-13, while another project held the gate. The
same device was away for 8.5 hours earlier in the day and needed a physical restart, so this is
not something the host side can wait out.

When it answers, two gate calls finish the phase:

```bash
# task A and the HTP stage one, one run, about 20 minutes
bash /d/npu-gate/gate.sh with --project oasis --min-mem 6 -- bash -c   'bash oasis-htp/phase03-htp/scripts/run-a-profile.sh; bash oasis-htp/phase03-htp/scripts/run-b1-stage.sh'
# production A/B/A/B, about 45 minutes, only if stage one shows the HTP takes the matmuls
bash /d/npu-gate/gate.sh with --project oasis --min-mem 6 -- bash oasis-htp/phase03-htp/scripts/run-b2-ab.sh
```

`run-b2-ab.sh` checks the md5 of the deployed binary and skel before it starts, so a stale
deployment stops the run instead of producing numbers from the wrong code.

State to carry: branch `codex/w3-htp`, build dirs `build-w2-android` (CPU only, task A) and
`build-w3-android` (HTP, built from a clean worktree at `fcd146d4b`). The device already holds
the real weight GGUFs and the `refs/steps100` references under `/data/local/tmp/oasis`.

## Not done

- device task A breakdown (the profile script is ready)
- HTP matmul numbers: parity, A/B, split and kernel times, HTP buffer sizes, rpcmem
- two run self consistency with the HTP in the loop
- task C, blocked on the f32 `v` requirement described above
