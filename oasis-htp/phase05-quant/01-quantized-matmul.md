# W5: quantized weights for the DiT matmul

Status: Tasks A to E measured. The format the real weights ask for is a 6 bit mix. The q6 arm
runs the production frame **1.68x faster** than the f32 arm at two frames and 1.85 to 1.96x over
eight frames, and the whole gain is the DSP kernel (1128 to 427 ms per forward). At 100 denoise
steps its frame lands at **47.3 dB**, and its eight frame rollout drifts to **36.8 dB** against
f32. The q8 mix lands at **56.4 dB** at two frames and **39.5 dB** at eight, at the same frame
time. Neither quantized arm is near the 60 dB pixel line, so both continuations report a miss and
adoption stays with the owner.

## What this phase adds

| piece | where |
|---|---|
| `llama-oasis-quantize`: GGUF re-quantizer and per-tensor error report | `tools/oasis/oasis-quantize.cpp` |
| `--htp-sweep-quant`: the five DiT weight shapes times the candidate types, on the DSP | `tools/oasis/oasis-htp-sweep.cpp` |
| real-weight distribution and candidate table | `scripts/weight-dist.py`, `scripts/sum-candidates.py` |
| device runs: deploy and breakdown, production A/B, frame pull | `scripts/run-c0-deploy.sh`, `run-c1-prod-ab.sh`, `run-c2-frames.sh` |
| device run: the q8 mix at the production shape, four runs and one profile | `scripts/run-e1-q8.sh` |
| device run: eight frame autoregressive arm, one arm per gate call | `scripts/run-d-8frame.sh` |
| device runs: pilot over all eight windows, stall diagnosis | `scripts/run-d0c-pilot.sh`, `run-d0-diagnose.sh`, `run-d0b-repro.sh` |
| log summarizers: split, DSP kernel and CPU op time, clock windows | `scripts/sum-profiles.py`, `scripts/sum-clock.py` |
| frame dump to PNG for the eye | `oasis-htp/tools/frames_to_png.py` |
| evidence | `artifacts/` |

No ggml source changed. The 27B and Inkling2 paths, their default behaviour included, are
untouched: the new code is inside the Oasis tool and behind an Oasis flag.

## Task A: the format the real weights ask for

### The parameter mass and the MAC mass are different tensor groups

Measured on `oasis500m.safetensors`, 165 two dimensional tensors, 607.5 M parameters:

| class | tensors | params, M | share | MAC per step, G | share |
|---|---|---|---|---|---|
| mlp fc1 | 32 | 134.2 | 22.1% | 19.33 | 33.2% |
| mlp fc2 | 32 | 134.2 | 22.1% | 19.33 | 33.2% |
| attn qkv | 32 | 100.7 | 16.6% | 14.50 | 24.9% |
| attn out | 32 | 33.6 | 5.5% | 4.83 | 8.3% |
| adaLN | 33 | 203.4 | 33.5% | 0.20 | 0.3% |
| t_embedder, final, cond | 4 | 1.4 | 0.2% | 0.01 | 0.0% |

MAC is per DiT step with a 2 frame window (m = 144 tokens); the conditioning matmuls run one
token, which is why a third of the parameters carry 0.3% of the MACs. So the adaLN group is a
memory decision, not a time decision: at f32 it is 812 MB of the 2.43 GB weight file.

### The outliers are in the conditioning group

From `artifacts/weight-dist.json`, per class, averaged over the tensors:

| class | kurtosis | fraction past 6 sigma | worst row rms / median |
|---|---|---|---|
| adaLN | 7.89 | 4.9e-4 | 17.4 |
| external_cond | 20.1 | 2.3e-3 | 8.4 |
| attn qkv | 4.62 | 1.7e-4 | 3.7 |
| mlp fc1 | 4.22 | 1.1e-4 | 4.4 |
| mlp fc2 | 3.51 | 4.0e-5 | 2.4 |
| attn out | 3.17 | 1.0e-5 | 2.8 |

The token matmuls are close to Gaussian and quantize like a normal transformer; the adaLN
weights are not, so they take 8 bits. The 25 wide action projection cannot take a 256 block
type at all and stays f32.

### The candidate table

Every 2-D tensor, the ggml encoder of each type, real weights (`artifacts/candidates.txt`).
`mac_rel` weights the error by the MAC count above; `worst` is the worst tensor of the type.

| type | bpw | MiB | mac_rel | worst rel | adaLN rel |
|---|---|---|---|---|---|
| q2_K | 2.625 | 190.1 | 3.01e-01 | 3.39e-01 | 2.22e-01 |
| iq2_s | 2.562 | 185.6 | 2.70e-01 | 3.23e-01 | 2.49e-01 |
| iq3_xxs | 3.062 | 221.8 | 2.16e-01 | 2.50e-01 | 2.15e-01 |
| iq3_s | 3.438 | 248.9 | 1.69e-01 | 1.90e-01 | 1.43e-01 |
| q3_K | 3.438 | 248.9 | 1.54e-01 | 1.85e-01 | 1.21e-01 |
| mxfp4 | 4.250 | 307.8 | 1.16e-01 | 1.30e-01 | 1.11e-01 |
| q4_0 | 4.500 | 325.9 | 8.16e-02 | 1.15e-01 | 6.80e-02 |
| iq4_xs | 4.250 | 307.8 | 7.83e-02 | 9.42e-02 | 6.73e-02 |
| iq4_nl | 4.500 | 325.9 | 7.77e-02 | 9.31e-02 | 6.64e-02 |
| q4_K | 4.500 | 325.9 | 6.68e-02 | 8.59e-02 | 5.52e-02 |
| q5_K | 5.500 | 398.3 | 3.39e-02 | 4.35e-02 | 2.82e-02 |
| q6_K | 6.562 | 475.2 | 1.67e-02 | 2.26e-02 | 1.39e-02 |
| q8_0 | 8.500 | 615.5 | 5.08e-03 | 7.22e-03 | 4.21e-03 |

The iq2_s, iq3_xxs, iq3_s and iq4_xs rows use a 32 row stride sample per tensor: the LUT
search encoders cost minutes per tensor at full size. The rest are full tensors. The 4 bit
family sits between 6.7e-2 and 1.2e-1, the 6 bit at 1.7e-2, and every type loses most of its
accuracy on the adaLN group, which is the second reason that group stays at 8 bits.

### Choice

`mix-q6`: q6_K for fc1, fc2, qkv and out; q8_0 for adaLN, t_embedder and the patch embed; f32
for the biases, the rope frequency tables and the 25 wide action projection. 549.7 MB against
2431.8 MB of f32, 4.4x smaller, MAC weighted weight error 1.82e-2.

`mix-iq4` is the alternative and is fully measured: iq4_xs for the token matmuls, q8_0 for the
rest, 433.3 MB, error 7.80e-2. It is 116 MB smaller and costs 3.4x more weight error, which the
pixel numbers below turn into 12 dB.

adaLN at q8_0 is 204 MiB of both files. At q6_K it would be 158 MiB with 3.3x the error on the
group that carries the residual modulation of every block, so the 46 MiB stays.

### Conversion

`llama-oasis-quantize --in dit-f32.gguf --out dit-q6.gguf --scheme mix-q6`. The tool reads the
tensor table, encodes rows with `ggml_quantize_chunk` (the same encoder llama-quantize uses),
and writes a GGUF with the same metadata. No loader change was needed: the model loader puts
the weight context on the HTP buffer with WEIGHTS usage, and that path already sets the repack
flag for every type the backend tiles.

## Task B: the error

### Weight error of the converted files

`--check` dequantizes the stored file and compares it with the f32 source, tensor by tensor
(`artifacts/check-mixq6.txt`, `artifacts/check-mixq4.txt`):

| mix | total rel | MAC weighted rel | worst tensor |
|---|---|---|---|
| mix-q6 | 7.779e-03 | 1.815e-02 | qkv block 11, 1.984e-02 |
| mix-iq4 | 3.322e-02 | 7.801e-02 | qkv block 11, 8.364e-02 |

### Output error, host, 4 steps, 3 frames

Reference dumps from the vendor code, seed 1234, the same run the W2b host gate uses. Worst
over the 16 measured tensors per rollout, and the frames against the reference frames:

| mix | worst rel | worst rms | min cos | pixel PSNR | SSIM |
|---|---|---|---|---|---|
| f32 (W2b) | 9.465e-05 | 4.0e-05 | 0.999999 | 138.5 / 135.8 / 135.8 | 1.0000000 |
| mix-q6 | 1.236e-01 | 4.065e-02 | 0.997986 | 138.5 / 68.79 / 67.94 | 0.9999838 |
| mix-iq4 | 3.498e-01 | 1.345e-01 | 0.978253 | 138.5 / 56.73 / 55.96 | 0.9997609 |

Frame f00 is the given first frame, not generated, so it matches at 138.5 dB in every arm.
The latent rel error of a 4 step rollout is large in every quantized arm because four steps
from noise amplify any weight difference; the pixel metric is what the eye sees, and 56 dB is
already inside one 8 bit step (48 dB is one LSB rms).

## Gate proposal for the quantization arm

Measured worst values above, plus margin. The proposal is in two variants because the owner
picks the format, and the gate has to match the format.

Common to both: the f32 arm keeps its frozen gate (rel 3e-4, cos 0.999999, pixel 60 dB); the
run must be finite, the frames inside [0, 1], and the two runs of one arm must give the same
frame hash.

| gate | mix-q6 host | mix-q6 device | propose | mix-iq4 host | propose |
|---|---|---|---|---|---|
| rollout tensor rel | 1.236e-01 | 1.179e-01 | 2.5e-01 | 3.498e-01 | 6.0e-01 |
| rollout tensor rms | 4.065e-02 | 3.543e-02 | 9.0e-02 | 1.345e-01 | 3.0e-01 |
| rollout tensor cos | 0.997986 | 0.998249 | 0.995 | 0.978253 | 0.97 |
| pixel PSNR | 67.94 dB | 68.71 dB | 60 dB (unchanged) | 55.96 dB | 50 dB |
| pixel SSIM | 0.9999838 | not captured | 0.9995 | 0.9997609 | 0.9990 |

The 2x margin on rel and rms, and 0.995 on cos, are there because the device adds activation
quantization that the host arm does not have: the DSP kernel converts f32 activations to q8_0
per tile, so the device numbers will be somewhat worse than these host numbers. If the device
arm misses even the proposed gate, the run is reported as a miss with its numbers, not as a
pass.

Under the q6 choice the pixel gate does not move, which is the reason to propose it first: a
quantized arm that keeps the existing 60 dB line is a much stronger result than one that needed
the line moved.

Frozen by the owner on 2026-12-14: option 1, mix-q6 with the table above, the 60 dB pixel line
unchanged, the f32 arm on its W2 gate, and a miss reported as a miss with numbers. The frozen
gate is what Task C below measures, and the pixel line is where it misses.

## Task A3: the quantized graph on the HTP

`mix-q6` on the device, same 4 step, 3 frame rollout as the host arm, `GGML_OASIS_HTP_MM=1` and
`GGML_OASIS_CPU_POOL=1`, one gate run (`scripts/run-a3-smoke.sh`):

- the scheduler puts **166 of 1949 matmul nodes on the HTP**, the same count as the f32 arm, so
  the type change does not move or drop a single node
- worst tensor over the 16 rolled tensors: rel 1.179e-01, rms 3.543e-02, cos 0.998249, against
  host 1.236e-01 / 4.065e-02 / 0.997986. The device arm is not worse than the host arm, so the
  activation quantization the DSP kernel does (f32 to q8_0 per tile) is not visible in these
  numbers
- pixels: PSNR 69.42 dB and 68.71 dB, against host 68.79 and 67.94. Frame f00 is the given
  image, 138.66 dB
- 722 ms per forward at the 2 frame window and 1316 ms at 3 frames, at the clock state the
  trace below shows (cpu0 between 787 MHz and 3.19 GHz, no doze). The W4 production f32 arm
  measured 1768 to 2130 ms per forward, so this is already more than twice as fast, but the
  smoke is 4 steps, not the production A/B; the A/B below decides
- memory: loading the 550 MB weight file leaves MemAvailable at 6.11 GB right after exit and
  6.23 GB before the rollout. The peak during a run is taken from the production run

### The weight type sweep, and why the 2 bit assets do not apply here

One dispatch of one matmul, median of 8, on the HTP, at the five weight shapes of the model
(`artifacts/sweep-types.txt`). The numbers are microseconds; the last column is the f32 time
divided by the type time, so above 1 means the type is faster.

| shape | k | m | n | f32 | q4_K | q6_K | q8_0 | iq4_xs | iq2_s | iq3_s |
|---|---|---|---|---|---|---|---|---|---|---|
| fc1 | 1024 | 4096 | 144 | 622.8 | 1.60x | 1.48x | 1.38x | 0.25x | 0.02x | 0.0001x |
| fc2 | 4096 | 1024 | 144 | 454.0 | 1.36x | 1.30x | 1.37x | 0.17x | 0.02x | 0.0001x |
| qkv | 1024 | 3072 | 144 | 419.6 | 1.56x | 1.14x | 1.45x | 0.22x | 0.02x | 0.0001x |
| out | 1024 | 1024 | 144 | 405.0 | 1.61x | 1.51x | 1.58x | 0.51x | 0.06x | 0.0004x |
| adaLN | 1024 | 6144 | 1 | 585.9 | 1.92x | 1.85x | 1.73x | 2.00x | 0.06x | 0.01x |

- at the token shapes the kernel is compute bound, so 4, 6 and 8 bits land within 15% of each
  other: the weight bytes are not what the DSP waits on. The 6 bit choice costs nothing on the
  DSP against 4 bits
- the IQ families are the opposite: iq4_xs is 2 to 6 times slower than f32 at the token shapes,
  and iq2_s and iq3_s are 20 to 10000 times slower. The LUT decode is per value, and 144 tokens
  do not amortise it. The 32x32 IQ tiles that pay on the 27B model do not pay on this shape mix
- iq4_xs wins only at the adaLN shape (m = 6144, n = 1), where the kernel is memory bound and
  fewer bytes is all that matters

A single node dispatch is not the production per node cost (the production batch packs 166
nodes per submission, and the W4 profile attributed 5.9 ms per node), so this table ranks types
and does not predict the frame. The frame comes from the A/B.

The per-type driver aborted its first dispatch (dspqueue_read failed, 0x2e) because it put the
activation into the same buffer as the tiled weight. The model keeps them apart; the driver now
does too.

## Task C: the production A/B, 100 steps per frame

Four runs in the order a1 b1 b2 a2, so each arm has its own self consistency pair and the clock
state is shared, 60 s between runs, screen held awake with a per second clock trace. Both arms:
`OASIS_THREADS=8`, `GGML_OASIS_HTP_MM=1`, `GGML_OASIS_CPU_POOL=1`, frames 2, steps 100, seed
1234. The quantized arm runs the frozen quantization gate; the f32 arm keeps the W2 gate.

The deployment is one gate run (`scripts/run-c0-deploy.sh`) that pushes the three files and
refuses to measure unless the md5 matches on both sides; `run-c1-prod-ab.sh` repeats the same
check before it times anything, so the numbers belong to the files below. The reference these
runs compare against is the 100 step run of the synthetic prompt on the device, `refs/steps100`,
which is a different prompt from the vendor `snippy` dump; Task D explains why that matters.

| file | md5 |
|---|---|
| `llama-oasis` | 2bd276eeba64c43cf4775a15b6a84174 |
| `libggml-htp-v81.so` | ad11c820a4500ddc32174aadb25a03fd |
| `oasis-dit-q6.gguf` | 20dbb55926589c92aa8e503ddece4766 |

| run | arm | ms/forward | frame wall ms | f01 PSNR dB | f01 frame hash |
|---|---|---|---|---|---|
| a1 | f32 | 1938.6 | 193913 | 124.610 | 6d5aa1ec |
| b1 | mix-q6 | 1237.7 | 123843 | 47.329 | 68189464 |
| b2 | mix-q6 | 899.8 | 90023 | 47.329 | 68189464 |
| a2 | f32 | 1643.2 | 164370 | 124.610 | 6d5aa1ec |
| pair mean | | 1790.9 against 1068.8 | 179142 against 106933 | | |

Pair means give **1.68x** for the quantized arm. The two pairs differ (1.57x and 1.83x) because
the device clock moved between them, which is why the pair means and the mechanism below decide
the result and the totals do not. Dividing the per run times by the median cpu0 of their own
clock window gives 1.80x, and the slower pair still gives 1.57x.

### Clock state

| run | cpu0 median MHz | cpu0 min to max MHz | samples not Awake |
|---|---|---|---|
| a1 | 1785.6 | 1555 to 3034 | 0 of 33 |
| b1 | 1670.4 | 1670 to 1997 | 1 of 21 |
| b2 | 1996.8 | 1555 to 1997 | 0 of 16 |
| a2 | 1555.2 | 1114 to 2227 | 0 of 30 |

The full trace is `artifacts/c1-clock-raw.txt`, one sample per second. b1 lost one sample to a
doze; the sampler wakes the screen on the next sample and the run kept its numbers. No run sits
on the 384 or 768 MHz floor of W2a, and none is clamped for its whole length, so all four runs
count. The clocks do not line up across runs, which is the reason this report uses paired
differences and the DSP kernel time, not totals.

### The gain is the DSP kernel, and it is the whole gain

| per forward | f32 | mix-q6 | delta |
|---|---|---|---|
| DSP matmul kernel | 1128.1 ms | 426.6 ms | -701.5 ms |
| HTP dispatch | 23.9 ms | 15.0 ms | -8.9 ms |
| wall minus the two above | 786.6 (a1) / 491.2 (a2) | 796.1 (b1) / 458.2 (b2) | +9.5 / -33.0 ms |

a1 minus b1 is 700.9 ms against a DSP plus dispatch delta of 710.4 ms, and a2 minus b2 is
743.4 ms. In both pairs the whole wall difference lands on the DSP kernel, and the residual CPU
side is equal within 9 to 33 ms. The quantized arm adds no CPU work per forward, which the
identical split count (167 CPU, 166 HTP) and the identical node set also predict: the weight
decode happens on the DSP, and the host repack happens once at load.

The DSP time is reproducible to 0.01 to 0.04 percent, which is what makes this conclusion
stronger than the wall: 4511.7 and 4512.3 ms over 4 forwards for f32, 1706.9 and 1706.3 ms for
mix-q6 (`artifacts/c0-breakdown.txt`). The wall drifts by up to 38 percent between runs; the
kernel does not.

### Why the DSP win is 2.6x when the single node sweep said 1.3x

The sweep dispatches one matmul eight times and takes the median, so the weight is in cache after
the first dispatch. The production frame touches the whole weight set once per forward and streams
it from DRAM: 2319.1 MB at f32 against 545.2 MB at mix-q6, and the sweep's 0.4 to 0.6 ms per call
becomes 6.8 ms per call in the frame for f32. The production dispatch is memory bound where the
single node sweep is compute bound, and the 4.25x smaller weight set is what the frame sees. The
sweep ranks types for one node; it does not predict the frame, as it says above.

### Memory and load

| | f32 | mix-q6 |
|---|---|---|
| weight file | 2431.8 MB | 549.7 MB |
| weights in the load table | 2319.1 MB | 545.2 MB |
| DiT load time | 2478.5 ms | 2927.9 ms |
| MemAvailable min during a run | 6.00 to 6.33 GB | 7.67 to 7.68 GB |
| VmRSS max | 950 MB | 950 MB |

The quantized set frees 1.3 to 1.7 GB of MemAvailable during a run. The weights live in the HTP
buffer, not in the process RSS, which is why VmRSS does not move. The load costs +449 ms because
the host repacks the tiled weights once, against a 90 to 194 s frame.

### Gate result: the pixel line misses at the production length

| gate | frozen | f32 arm | mix-q6 arm | verdict |
|---|---|---|---|---|
| pixel PSNR f01 | 60 dB | 124.610 | 47.329 | f32 pass, mix-q6 **miss** |
| pixel PSNR f00 (given frame) | 60 dB | 134.510 | 134.510 | both pass |
| pixel SSIM f01 | 0.9995 | 1.0000000 (W2b 100 step frames) | 0.9983966 | f32 pass, mix-q6 **miss** |
| rollout tensor rel / rms / cos | 2.5e-1 / 9.0e-2 / 0.995 | 1.523e-5 / 3.507e-6 / 1.000000 at 4 steps | 1.179e-1 / 3.543e-2 / 0.998249 at 4 steps | both pass at 4 steps |
| two runs of an arm give one hash | required | 6d5aa1ec twice | 68189464 three times | pass |
| frames finite, inside [0, 1] | required | yes | yes | pass |

The f32 SSIM is measured on the W2b 100 step device frames, because today's f32 runs lost theirs
to the pull defect below. Those frames agree with the same reference at 124.421 dB, and today's
f32 arm reaches 124.610 dB, so the row represents the f32 arm.

The 4 step arm gave 69.4 dB and the 100 step arm gives 47.3 dB. All three mix-q6 runs give the
same 47.329 dB and the same frame hash, so this is the format and not noise. 47.3 dB is an rms of
4.3e-3 on [0, 1], about 1.1 of an 8 bit step, with max_abs 0.228 on the single worst pixel, and
SSIM 0.9983966.

### The frame images

`artifacts/frame-f01-ref.png` is frame f01 from the reference dump and `artifacts/frame-f01-q6.png`
is the same frame from the third mix-q6 run (hash 68189464, the frame b1 and b2 also produced).
They are written from the `.bin` dumps by `tools/frames_to_png.py`, 360x640 RGB, 8 bit.

On the 8 bit images the two frames differ by a mean of 0.54 of one step per channel, with 2.2
percent of the channels above two steps and the worst channel at 58 steps. That is the number
behind the eye check that option 1 below asks for.

The pull defect that lost the frames of a1, b1, b2 and a2: `adb pull` was given a remote path that
had been through `cygpath`, so adb looked for `C:/msys64/data/...` and failed. The first script
suppressed the error and deleted the device copy; the second printed it and kept the copy. The
fixed script pulls one file at a time, checks the reference pull before the long run, and keeps the
device copy if a pull fails.

The proposal above was built from 4 step numbers and it does not hold at the production length.
That is a defect in the proposal, not a surprise in the model: a 100 step denoise loop applies
the weight error 100 times per frame. The 4 step arm cannot see that accumulation.

### What the result supports

- the speed claim is supported: 1.68x by pair mean, 1.80x after dividing out the clock median,
  1.57x in the slower pair, with the mechanism measured separately
- the numeric claim is not: mix-q6 cannot claim the frozen 60 dB pixel gate at 100 steps
- a higher precision mix would need about 10 dB to reach the line. Scaling the 100 step error by
  the weight error of q8_0 token matmuls (3.3x smaller) predicts about 57 dB, which is an
  estimate and still short. A format that holds 60 dB at 100 steps is not in the measured table

## Task E: the q8 mix at the production length

The q8 mix is Q8_0 for every two dimensional tensor whose row takes a 32 block, so it is the
whole weight set at 8 bits except the f32 leftovers: 617.2 MB. Weight error from
`artifacts/check-mixq8.txt`: total rel 2.522e-03, MAC weighted 5.525e-03, worst tensor
7.222e-03. The conversion is one row in the same scheme table (`mix-q8`), no new encoder.

Host, 4 steps, 3 frames, same reference dump: pixels 138.52 / 74.37 / 77.28 dB, against
mix-q6 138.5 / 68.79 / 67.94. So the host already predicted more than the 3 dB the format
bought in Task C, and the production run is what decides.

One gate run deploys the file, checks the md5 on both sides, then times four production runs
and one profiled 4 step run (`scripts/run-e1-q8.sh`). All four runs give the same frame hash
and the same 56.384 dB, so the arm is deterministic at this length.

| run | ms/forward | frame wall ms | f01 PSNR dB | f01 hash | cpu0 med MHz |
|---|---|---|---|---|---|
| e1 | 2176.8 | 217755 | 56.384 | df257c03 | 1670 |
| e2 | 1372.9 | 137286 | 56.384 | df257c03 | 1555 |
| e3 | 1242.0 | 124201 | 56.384 | df257c03 | 1670 |
| e4 | 1310.6 | 131059 | 56.384 | df257c03 | 1670 |

e1 is the first run after the 617 MB push and it is 66 percent above e3 at the same clock
median, with 3.3 GB of the memory drop against 1.8 GB in the other three. The pushed file was
still being written back while e1 ran, so e1 is in the table and out of the speed mean. The
same first run after a deploy effect is visible in Task C, where a1 is 18 percent above a2.
The three clean samples are 1242.0, 1310.6 and 1372.9 ms, mean 1308.5, median 1310.6.

| per forward | f32 | mix-q6 | mix-q8 |
|---|---|---|---|
| DSP matmul kernel | 1128.1 ms | 426.7 ms | 399.1 ms |
| DSP kernel per call | 6.80 ms | 2.571 ms | 2.404 ms |
| HTP dispatch | 23.9 ms | 15.0 ms | 30.2 ms (profiled) |
| HTP matmul nodes | 166 | 166 | 166 |
| CPU splits | 167 | 167 | 167 |

The q8 kernel is 6.5 percent faster than the q6 kernel while it streams 72 MB more per
forward, so at this shape the kernel is limited by the decode work and not by the bytes. The
wall follows: at the same clock median q8 gives 1242.0 ms against q6 1237.7 ms in Task C, so the
two formats cost the same frame, and q8 is 1.5 to 1.6x faster than the f32 arm.

| | f32 | mix-q6 | mix-q8 |
|---|---|---|---|
| weight file | 2431.8 MB | 549.7 MB | 617.2 MB |
| weights in the load table | 2319.1 MB | 545.2 MB | 617.2 MB |
| DiT load time | 2478.5 ms | 2927.9 ms | 1392.6 ms |
| MemAvailable drop per run | 2.9 to 3.9 GB | 1.98 GB | 1.66 to 1.83 GB |

The q8 load is faster than the q6 load because the q6 repack costs more than the q8 one.

### Gate result for q8

| gate | frozen | mix-q8 | verdict |
|---|---|---|---|
| pixel PSNR f01 | 60 dB | 56.384 | miss |
| pixel SSIM f01 | 0.9995 | 0.9997578 | pass |
| two runs of the arm give one hash | required | df257c03 four times | pass |
| frames finite, inside [0, 1] | required | yes | pass |

56.384 dB is 9.06 dB better than mix-q6 and 3.6 dB under the 60 dB line. The Task C estimate
of about 57 dB was 0.6 dB optimistic. q8 does not reach the line either.

## Task D: autoregressive quality over eight frames

Task C generated one frame from the given one, so its miss says nothing about error that feeds
back into the next frame. This task rolls eight frames per arm at 100 steps and measures the
pixels per frame on two axes: the quantized arm against the f32 arm, and each arm against the
reference where a reference frame exists.

### The action sequence for eight frames

The reference dump holds three frames of `snippy.actions.pt`, because that is how long the
vendor run was. The DiT window is `max(0, i + 1 - 32)` frames, so the window grows with the
frame index: frame i runs T = i + 1 frames, which is the vendor loop and not a choice here. The
new frame i needs actions up to i, so the first run needs eight frames of actions.

`actions.bin` for eight frames is built from the same `snippy.actions.pt` with the vendor
`one_hot_actions`: rows 0 to 2 are byte identical to the reference `actions.bin`, so f01 and f02
see exactly the reference actions, and rows 3 to 7 extend the same sequence. The script pushes
the two files of `refs/f8` and checks their md5 before the long run.

### The run that was killed, and what it taught

The first f32 attempt was killed after 12 minutes. Its log was empty and the cpu0 clock sat on
the idle floor, which read as a stall. Both readings were misleading: the CLI block buffers its
output when stdout is a pipe, so the log stays empty until the process exits, and the pilot
below shows the same low clock stretches on runs that finish, because at T = 2 to 8 the DSP owns
most of the frame and the CPU side is a small share. A q6 run at 100 steps across two windows,
started to reproduce the suspected stall, finished as well, and the same f32 command on the
second attempt completed in 60 minutes. No number from the killed run is used.

| pilot, f32, 3 step average | T=2 | T=3 | T=4 | T=5 | T=6 | T=7 | T=8 |
|---|---|---|---|---|---|---|---|
| ms/forward | 1703.7 | 2917.4 | 4033.1 | 5080.2 | 5987.4 | 6828.9 | 7466.0 |

The sum is 34.0 s per step across the seven generated windows, so the f32 arm was expected at
about 57 minutes and the q6 arm at about 31 minutes per run. The measured f32 total was 59.5
minutes of DiT.

### Which reference this run can use

The device holds two reference sets and they are not the same prompt. `refs/steps100` is the
100 step run of the synthetic prompt that W2b used for the production baseline, and it is what
Task C measured against. The vendor dump is the `snippy` frame at 4 steps, and its frame 0 is
11.68 dB away from the frame 0 of `refs/steps100`. A run reads the prompt latent from the parity
directory, so an arm can be compared only with the reference of its own latent.

The eight frame arms run on the vendor latent: the action rows of the first three frames are the
reference rows, and the vendor dump is the only pixel reference for those frames. There is no
100 step run on the vendor latent, so the absolute pixel axis of this task stops at frame 0,
where the decoded given frame lands at 138.662 dB against `ref-a` (which only proves the decode
and the latent). The accumulation is judged on the q6 against f32 axis, which is what the pass
condition of this task asks for. The 100 step absolute numbers stay those of Task C on its own
reference.

### f32 arm, eight frames, 100 steps

One gate run, `scripts/run-d-8frame.sh` with `ARM=f32`, 8 frames, 100 steps, seed 1234,
`OASIS_THREADS=8`, `GGML_OASIS_HTP_MM=1`, `GGML_OASIS_CPU_POOL=1`. The run took 60 minutes. The
measured window times are within 0.1 percent of the pilot at T=2 and up to 11 percent above it at
T=8, because the pilot averages three forwards per window and the first forward of a new window is
cheaper than the steady state.

| frame | window T | ms/forward | frame wall ms |
|---|---|---|---|
| f01 | 2 | 1701.7 | 170230 |
| f02 | 3 | 2975.7 | 297739 |
| f03 | 4 | 4024.0 | 402618 |
| f04 | 5 | 5176.3 | 517964 |
| f05 | 6 | 6317.9 | 632232 |
| f06 | 7 | 7204.2 | 720908 |
| f07 | 8 | 8275.6 | 828151 |

The whole run is 3.57e6 ms of DiT plus 8 VAE decodes at 3.8 to 4.0 s each. MemAvailable fell from
8.42 to 4.47 GB, and the process swapped up to 25 MB at its peak, far under the 1.5 GiB guard.

### q6 arm, eight frames, 100 steps, twice

Two runs in one gate call, same weights and flags as the f32 arm. Both pass, and all eight frame
hashes are equal between the two runs (`artifacts/d2-run.txt`).

| run | ms/forward at T=2, 3, 4, 5, 6, 7, 8 | DiT total |
|---|---|---|
| d2 | 835.8, 1480.7, 1982.1, 2463.0, 3210.5, 4041.2, 4573.3 | 1818.7 s |
| d2b | 913.6, 1517.8, 2012.0, 2823.8, 3455.5, 4008.8, 4564.7 | 1929.6 s |

The q6 arm is 1.85x to 1.96x faster than the f32 arm over the whole eight frame sequence,
against the 1.68x of Task C at two frames: the window grows for both arms, so the ratio stays and
even improves.

### The accumulation curve, q6 against f32

Frames f00 to f07, same latent, same actions, both decoded by the same VAE. `f01` is the first
frame the two arms generate from the same noise, so it is the seed of the curve.

| frame | PSNR dB | SSIM | rms | max_abs |
|---|---|---|---|---|
| f00 | identical | 1.0000000 | 0 | 0 |
| f01 | 48.958 | 0.9958286 | 3.565e-03 | 7.373e-02 |
| f02 | 46.570 | 0.9936406 | 4.693e-03 | 1.917e-01 |
| f03 | 46.036 | 0.9944804 | 4.991e-03 | 8.751e-02 |
| f04 | 44.767 | 0.9956291 | 5.777e-03 | 7.538e-02 |
| f05 | 42.458 | 0.9936243 | 7.535e-03 | 1.748e-01 |
| f06 | 39.652 | 0.9922995 | 1.041e-02 | 1.013e-01 |
| f07 | 36.806 | 0.9895628 | 1.444e-02 | 1.651e-01 |

The curve is not flat. The rms difference between the arms grows from 3.6e-3 at f01 to 1.4e-2 at
f07, a factor of four over six generated frames, and the per frame PSNR falls 2 to 3 dB per frame
after f03. The SSIM stays above 0.989, so the structure survives while the detail drifts. At the
two frame length of Task C the same arm gave 47.329 dB against the f32 reference, which is the
value this curve starts from: the two measurements agree at f01 within 1.6 dB, as they should,
because f01 is a two frame rollout.

The window grows with the frame index, so the later frames also see more context. The drift is
therefore the sum of two effects: the quantized weights feed back through the latents, and the
longer window gives each arm more different context. The task cannot separate them at this
length, and does not need to: what the production arm sees is this curve.

### q8 arm, eight frames

One gate run, same flags, `ARM=q8`. It costs 30.6 minutes of DiT, inside 5 percent of the q6 arm,
and its curve is the same shape one step higher:

| frame | PSNR dB | SSIM | rms | max_abs |
|---|---|---|---|---|
| f01 | 53.014 | 0.9989823 | 2.235e-03 | 4.552e-02 |
| f02 | 49.127 | 0.9988755 | 3.497e-03 | 5.108e-02 |
| f03 | 46.876 | 0.9986312 | 4.531e-03 | 4.731e-02 |
| f04 | 44.897 | 0.9992516 | 5.690e-03 | 3.551e-02 |
| f05 | 42.745 | 0.9988075 | 7.290e-03 | 1.304e-01 |
| f06 | 41.115 | 0.9986592 | 8.795e-03 | 5.322e-02 |
| f07 | 39.487 | 0.9977654 | 1.061e-02 | 5.097e-02 |

| frame | q6 against f32 dB | q8 against f32 dB |
|---|---|---|
| f01 | 48.958 | 53.014 |
| f02 | 46.570 | 49.127 |
| f03 | 46.036 | 46.876 |
| f04 | 44.767 | 44.897 |
| f05 | 42.458 | 42.745 |
| f06 | 39.652 | 41.115 |
| f07 | 36.806 | 39.487 |

Both arms drift, and the slope is the same after f03: q8 starts 4.1 dB above q6 and ends 2.7 dB
above it. Neither holds the 45 dB line to the last frame. q8 keeps a higher SSIM at the worst
frame (0.9978 against 0.9896) and half the rms difference at f07 (1.06e-2 against 1.44e-2).

### Speed over the eight frame sequence

| arm | DiT total | ratio against f32 |
|---|---|---|
| f32 | 3570 s | 1.00 |
| mix-q6 | 1819 s (d2), 1930 s (d2b) | 1.85 to 1.96 |
| mix-q8 | 1839 s | 1.94 |

The quantized arms keep their Task C advantage over the growing window, and q8 reaches the same
frame time as q6 at this length.

## Decision needed

The three formats are measured at both lengths now, and the numbers say the same thing twice: a
quantized arm buys speed and pays accuracy, and what it pays grows with the length of the run.

| arm | speed vs f32 at 2 frames | speed vs f32 at 8 frames | PSNR vs f32 at 2 frames | worst frame at 8 frames | SSIM there |
|---|---|---|---|---|---|
| f32 | 1.00 | 1.00 | - | - | - |
| mix-q6 | 1.68 | 1.85 to 1.96 | 47.329 | 36.806 (f07) | 0.9896 |
| mix-q8 | 1.50 to 1.60 | 1.94 | 56.384 | 39.487 (f07) | 0.9978 |

The instruction fixed three ways to decide. Against the measured numbers:

1. q6 flat, worst frame at 45 dB or better. No. The curve falls from 49.0 to 36.8 dB without
   flattening, and the two runs of the arm are bit identical, so this is the format and not noise.
2. q6 degrades and q8 is stable. q8 degrades too, 53.0 to 39.5 dB, with the same slope after f03.
   It is better than q6 at every frame and stable nowhere that matters.
3. both unstable. f32 HTP stays the production arm and quantization is recorded as an option for
   short rollouts. This is the case the numbers select.

Two things the numbers add to that picture:

- q6 is dominated by q8. Same frame time (1839 s against 1819 to 1930 s), 9 dB better at two
  frames, 2.7 dB better at the worst eight frame frame, for 72 MB more weights. There is no
  length at which q6 beats it.
- no quantized format is near the frozen 60 dB line at 100 steps. The two frame numbers are 47.3
  and 56.4 dB, the eight frame worst is 36.8 and 39.5 dB. A production gate written from these
  measurements would sit near 35 dB for q6 or 38 dB for q8, and it would gate the drift of the
  format, not the quality of the model.

The speed result does not depend on the choice: both quantized arms are 1.8 to 1.95x faster than
f32 HTP from two to eight frames. The gate does. Adoption is the owner's call, and the numbers
above are the whole measured input to it.

## Gate status after the runs

`bash /d/npu-gate/gate.sh status` at the end of the last measurement, 2026-12-15 04:36:09:
lock free, token none, MemAvailable 8283404 kB. Every run in Task D and Task E held the gate from
model load to rpcmem release, and each script prints the status before it exits.

## Reproduce

```bash
# distribution and candidate table, host only
python oasis-htp/phase05-quant/scripts/weight-dist.py \
  --safetensors D:/models/oasis/oasis500m.safetensors --out oasis-htp/phase05-quant/artifacts/weight-dist.json
./build-w2b-host/bin/Release/llama-oasis-quantize.exe --in /d/tmp/oasis-w2b/oasis-dit-f32.gguf \
  --report Q4_K,Q5_K,Q6_K --max-rows 0
python oasis-htp/phase05-quant/scripts/sum-candidates.py \
  oasis-htp/phase05-quant/artifacts/weight-dist.json oasis-htp/phase05-quant/artifacts/report-*.txt

# convert and check
./build-w2b-host/bin/Release/llama-oasis-quantize.exe --in /d/tmp/oasis-w2b/oasis-dit-f32.gguf \
  --out /d/tmp/oasis-w5q/oasis-dit-mixq6.gguf --scheme mix-q6
./build-w2b-host/bin/Release/llama-oasis-quantize.exe --in /d/tmp/oasis-w5q/oasis-dit-mixq6.gguf \
  --check /d/tmp/oasis-w2b/oasis-dit-f32.gguf

# host rollout and pixels
./build-w2b-host/bin/Release/llama-oasis.exe --model /d/tmp/oasis-w5q/oasis-dit-mixq6.gguf \
  --vae /d/tmp/oasis-w2b/oasis-vae-f32.gguf --dit-parity /d/tmp/oasis-w2b/ref-a --rollout \
  --frames 3 --steps 4 --seed 1234 --frame-dir /d/tmp/oasis-w5q/host-q6 --frame-ref /d/tmp/oasis-w2b/ref-a
python oasis-htp/tools/vae_pixels.py --ref /d/tmp/oasis-w2b/ref-a --our /d/tmp/oasis-w5q/host-q6

# device, one gate run each
bash /d/npu-gate/gate.sh with --project oasis --min-mem 7 -- bash oasis-htp/phase05-quant/scripts/run-c0-deploy.sh
bash /d/npu-gate/gate.sh with --project oasis --min-mem 7 -- bash oasis-htp/phase05-quant/scripts/run-c1-prod-ab.sh
bash /d/npu-gate/gate.sh with --project oasis --min-mem 7 -- bash oasis-htp/phase05-quant/scripts/run-c2-frames.sh

# q8: convert, check, then two timed runs and one profile on the device
./build-w2b-host/bin/Release/llama-oasis-quantize.exe --in /d/tmp/oasis-w2b/oasis-dit-f32.gguf   --out /d/tmp/oasis-w5q/oasis-dit-mixq8.gguf --scheme mix-q8
./build-w2b-host/bin/Release/llama-oasis-quantize.exe --in /d/tmp/oasis-w5q/oasis-dit-mixq8.gguf   --check /d/tmp/oasis-w2b/oasis-dit-f32.gguf
bash /d/npu-gate/gate.sh with --project oasis --min-mem 6 --   bash oasis-htp/phase05-quant/scripts/run-e1-q8.sh

# eight frame arms, one gate call each
ARM=f32 RUNS=1 bash /d/npu-gate/gate.sh with --project oasis --min-mem 7 --   bash oasis-htp/phase05-quant/scripts/run-d-8frame.sh
ARM=q6  RUNS=2 bash /d/npu-gate/gate.sh with --project oasis --min-mem 6 --   bash oasis-htp/phase05-quant/scripts/run-d-8frame.sh
ARM=q8  RUNS=1 bash /d/npu-gate/gate.sh with --project oasis --min-mem 6 --   bash oasis-htp/phase05-quant/scripts/run-d-8frame.sh
python oasis-htp/tools/vae_pixels.py --ref /d/tmp/oasis-w5/frames-d1 --our /d/tmp/oasis-w5/frames-d8

# summarize
python oasis-htp/phase05-quant/scripts/sum-profiles.py breakdown /d/tmp/oasis-w5/w5c0-p_*.log
python oasis-htp/phase05-quant/scripts/sum-profiles.py ab /d/tmp/oasis-w5/w5c1-a1.log /d/tmp/oasis-w5/w5c1-b1.log \
  /d/tmp/oasis-w5/w5c1-b2.log /d/tmp/oasis-w5/w5c1-a2.log
python oasis-htp/phase05-quant/scripts/sum-clock.py --log /d/tmp/oasis-w5/w5c1-run.txt --clock /d/tmp/oasis-w5/w5c1.clock.txt
python oasis-htp/tools/vae_pixels.py --ref /d/tmp/oasis-w5/ref-steps100 --our /d/tmp/oasis-w5/frames-c2
python oasis-htp/tools/frames_to_png.py --dir /d/tmp/oasis-w5/frames-c2 --out /d/tmp/oasis-w5/png-q6
```
