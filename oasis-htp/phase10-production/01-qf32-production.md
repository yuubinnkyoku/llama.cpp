# W10: the qf32 accumulator at production length

W9 kept the f32 dot product accumulator in qf32 and the seven window walk measured 1.277x with the
pixels bit identical. This phase runs the same kernel at production length, twice, and records what
the decision needs: the eight frame hashes, the window times against the W7 record, the memory, and
the gate status.

Measured on NX741J (Snapdragon 8 Elite Gen5, HTP v81), gate project `oasis`, 2026-12-17 00:34 to
02:21 in one gate hold. Env: `OASIS_THREADS=8 GGML_OASIS_HTP_MM=1 GGML_OASIS_CPU_POOL=1
GGML_OASIS_HTP_SHARED=1 GGML_HEXAGON_HOSTBUF=1 GGML_HEXAGON_MM_F32_QF32=1`. Eight frames, one
hundred denoise steps, f32 weights, matmul only plan, seed 1234, the W7 action sequence.

## Result

| item | run 1 | run 2 |
|---|---|---|
| window | 00:36:06 to 01:23:39, 47.6 min | 01:34:12 to 02:20:38, 46.4 min |
| frames | 8 | 8 |
| log verdict | `PASS: 0 failing steps` | `PASS: 0 failing steps` |
| hashes equal the W7 shared table | yes, all 8 | yes, all 8 |
| hashes on the device equal the pulled files | yes | yes |
| DiT time, sum of the seven windows | 2807.0 s | 2737.8 s |
| MemAvailable lowest | 4.12 GB | 5.95 GB |
| battery temperature | 33.0 to 53.0 C | 42.0 to 55.0 C |
| gate exit | 0 | 0 |

Both runs are bit identical to each other and to the W7 shared arm, which is the property the W10
acceptance test asks for. The qf32 accumulator keeps more bits than the shipped kernel, so the exact
agreement says the extra precision never crosses a frame boundary in this rollout.

## The hash table

| frame | run 1 | run 2 | W7 shared arm | |
|---|---|---|---|---|
| f00 | `200c66cd3d51a26ffa853d44ab2e0efa` | `200c66cd3d51a26ffa853d44ab2e0efa` | `200c66cd3d51a26ffa853d44ab2e0efa` | same |
| f01 | `e06f7ff6828e869edbfb879b70609371` | `e06f7ff6828e869edbfb879b70609371` | `e06f7ff6828e869edbfb879b70609371` | same |
| f02 | `4bb9cf7872c52303967d53725ef438b7` | `4bb9cf7872c52303967d53725ef438b7` | `4bb9cf7872c52303967d53725ef438b7` | same |
| f03 | `40cfb8aaa961429af9f0531a9ecc749a` | `40cfb8aaa961429af9f0531a9ecc749a` | `40cfb8aaa961429af9f0531a9ecc749a` | same |
| f04 | `b43709bf3f6b65e451a900ac1cf6a0a1` | `b43709bf3f6b65e451a900ac1cf6a0a1` | `b43709bf3f6b65e451a900ac1cf6a0a1` | same |
| f05 | `91c2d223a3067c37dd87e85533897443` | `91c2d223a3067c37dd87e85533897443` | `91c2d223a3067c37dd87e85533897443` | same |
| f06 | `728b497d462e33b7afc29cad53bdc062` | `728b497d462e33b7afc29cad53bdc062` | `728b497d462e33b7afc29cad53bdc062` | same |
| f07 | `74a1ba35c5d7212c4fdd7c91d7b0377f` | `74a1ba35c5d7212c4fdd7c91d7b0377f` | `74a1ba35c5d7212c4fdd7c91d7b0377f` | same |

The per frame `min max psnr` rows are also identical between the two runs, which is expected because
they compare against `refs/frames3` and that reference is a different case (W9 recorded the same
control). The gate for this phase is the hash table above, not that reference.

## Speed against the W7 record

Window times in ms per forward, one hundred forwards per window.

| window | W7 record | run 1 | ratio | run 2 | ratio |
|---|---|---|---|---|---|
| f01 T=2 | 1538.3 | 1410.4 | 1.091 | 1342.0 | 1.146 |
| f02 T=3 | 2628.7 | 2210.6 | 1.189 | 2214.7 | 1.187 |
| f03 T=4 | 3487.1 | 3245.6 | 1.074 | 2851.5 | 1.223 |
| f04 T=5 | 4393.6 | 3959.9 | 1.110 | 3849.4 | 1.141 |
| f05 T=6 | 5291.0 | 5076.2 | 1.042 | 4960.7 | 1.067 |
| f06 T=7 | 6145.5 | 5742.9 | 1.070 | 5733.4 | 1.072 |
| f07 T=8 | 6924.2 | 6424.9 | 1.078 | 6425.8 | 1.078 |
| DiT total | 3040.8 s | 2807.0 s | **1.083** | 2737.8 s | **1.111** |
| wall, whole rollout | 3060 s | 2853 s | 1.073 | 2786 s | 1.098 |

The strict reading of the acceptance line ("every window at 1.1x or better against the record") is not met:
f05 to f07 sit at 1.04 to 1.08 in both runs. The next two sections say why, because the record is a
different night.

### The clock correction is 1.000

| night | little cluster median | big cluster median |
|---|---|---|
| W7 record, 05:46 to 06:37 | 1114 MHz | 768 MHz |
| this night, both runs | 1114 MHz | 768 MHz |

The medians match, so the requested clock correction changes nothing and cannot explain the gap.
Both nights sit on the thermal floor of the big cluster.

### The like for like controls

Three controls ran on the same night, after the two production runs:

| control | basis | result |
|---|---|---|
| same window, base against qf32 (`c` pair, 02:23 to 02:29) | 2 frames, 100 steps, T=2 | 1678.1 to 1299.7 ms, **1.291x** |
| seven window walk, base against qf32 (`d` pair, 02:30 to 02:32) | 8 frames, 1 step | 1802 to 1422 at f01, median over windows **1.385x** |
| binary pair, W7 CLI against this night's CLI, shipped kernels | 2 frames, 100 steps, T=2 | 1597.2 and 1634.0 ms, which is 1.04x and 1.06x slower than the record |

The binary pair is the key one: with the shipped kernels and no qf32, this night's own binary walks
the same window at 1634.0 ms against the W7 record 1538.3 ms. That is the device and build drift, and
it is 1.06x. The production qf32 runs walk that window at 1342 to 1410 ms. Against the drift
corrected base (1597 to 1678 ms measured this night), the production window gain is **1.16x to
1.22x**.

That range matches the shape of the kernel: the gemm is 69 percent of the forward, the kernel is
1.28x, so the forward should be 1 / (0.69 / 1.28 + 0.31) = **1.18x**. The 1.083x and 1.111x against
the record are that gain multiplied by a device that is 1.04 to 1.06x slower tonight, not a smaller
kernel gain.

The loss grows with the window (f05 to f07 at 1.04 to 1.08, below the 1.18 prediction) in both runs,
which is the same drift the record itself shows: its f07 is 12 percent over the linear scaling of its
own f01, and run 2 is 20 percent over. The late windows are the throttled ones on both nights.

## The control that did not work

Two attempts to measure the shipped kernels at the production basis on this night ran after the
production pair, and neither is usable as a like for like control:

| attempt | window | start | f01 | f02 | f03 | why it does not count |
|---|---|---|---|---|---|---|
| 1 | 00:11 to 00:29 | 49.0 C, level 36 | 2720.0 | 3844.7 | 4116.8 | started hot from the previous night's work |
| 2 | 00:33 to 00:48 | 38.0 C, level 35 | 1840.9 | 3073.8 | 4453.9 | still 10 percent slower than the same kernels an hour earlier |

For scale, the same shipped kernels walked the same T=2 window at 1678.1 ms in the `c1` arm at 02:23,
at 1597.2 ms in the binary pair at 02:35, and at 1840.9 ms here. The device drifts by more than 15
percent between runs two hours apart, and the second attempt also started at 35 percent battery
while charging. Any ratio taken across those runs would measure the device, not the kernel, so this
phase reports no production length ratio from them, only the raw record comparison above and the
same hold pairs.

## Memory and thermal

| item | run 1 | run 2 |
|---|---|---|
| sampler samples at 1 Hz | 2431 | 2349 |
| MemAvailable at start, lowest | 8.38 GB, 4.12 GB | 9.30 GB, 5.95 GB |
| swap in use | no value recorded | no value recorded |
| battery temperature start, peak | 33.0 C, 53.0 C | 42.0 C, 55.0 C |
| skin sensor peak | 57.4 C | 58.1 C |
| vector core sensor peak | 103.8 C | 103.5 C |
| CPU0 zone peak | 103.5 C | 89.2 C |
| uptime | 332087 s to 338472 s | same boot |

No reboot, no CLI process left behind (`== procs 0`), and both runs released the gate normally.

## Gate status

The production hold printed no status block of its own, the gate wrapper reported
`[gate] MemAvailable=7GB >= 7GB OK` at 00:34:44 and the hold closed at 02:21:13. The follow up hold
that ran the controls printed this:

```
== NPU gate status 2026-12-17 02:33:00 ==
lock:   HELD project=oasis pid=105725 since=2026-12-17 02:23:06 age=1s src=heartbeat
token:  oasis pid=105725 at 2026-12-17 02:23:06
mem:    MemAvailable=9 GB (9927144 kB)
```

## Decision material

- Bit identical at production length: yes, twice, all eight frames, both against each other and
  against the W7 shared arm.
- Gain against the W7 record: 1.083x and 1.111x on the DiT, 1.073x and 1.098x on the whole rollout.
- Gain like for like: 1.16x to 1.22x at the first window, 1.291x on the c pair, 1.385x median on the
  d pair.
- The strict "every window at 1.1x or better against the record" line is not met at f05 to f07.
- The measurement that would settle it is one base (no qf32) production length run on the same night
  as a qf32 run, about 95 minutes. Two shorter base attempts ran after the pair and both were spoiled
  by device drift (section above), and the full length version was dropped so that the gate was free
  for the W7.3 night window at 03:00.
- The adoption decision is Vibe's. The env gate `GGML_HEXAGON_MM_F32_QF32` stays as it is either way,
  and the default path of every other model is untouched.

## Incidents and traps

- The phone was on the charger when run 1 started (`AC powered: true`, 33.0 C) and off it later in
  the run; run 2 was on the charger for its whole length. The W7 record carries no battery trace, so
  the charger state of the record night is unknown. This is the main uncontrolled difference.
- The sampler reads VmSwap from `/proc/<cli>/status`, and the shell is not allowed to read that file for the CLI process, so every swap column is empty. The absence of a swap figure is not evidence that the run did not swap.
- `gate.sh` cannot read MemAvailable when more than one adb device is attached, because its probe has
  no `-s`. During this session the phone showed three serials (USB, tailnet, USB net) and the status
  command printed `端末到達不能`. A call that sets `NPU_ADB_SERIAL` avoids this; the hold above was
  started with a single device attached.
- The controls file names use the tags of the previous session (`c1`, `c2`, `d1`, `d2`); the run was
  one hold, not four.
