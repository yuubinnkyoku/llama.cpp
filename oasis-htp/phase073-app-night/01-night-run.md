# W7.3: the app run in the night window

W7.2 closed the app on the W6 arm and left one question open: the run that completed started at 03:31,
every daytime attempt was force stopped, and the vendor power service decides night and daytime
differently. This phase spends the one night attempt with the shared activation buffer back on.

Result: the app was force stopped by `com.zte.thermald` at 03:46:56, 29.7 minutes in, in the middle of
frame f05. Five of the eight frames exist and all five are bit identical to the W7 shared table. The
day and night hypothesis does not hold: the same daemon, with the same package sweep, acts at night.

## Preparation

- `OasisRunner.kt` carried the two W7.1 env lines again (`GGML_OASIS_HTP_SHARED=1`,
  `GGML_HEXAGON_HOSTBUF=1`) and the APK was rebuilt with `-Pandroid.newDsl=false`. It was not
  committed, per the instruction; the working tree is clean again and HEAD stays at `8909068`.
- APK `app-w73.apk`, 255529728 bytes, md5 `83159aa8`, which is the same file the W7.1 attempt used.
  The packaged `liboasis_cli.so` is `553fbe5c` (the W7 CLI) and `classes9.dex` carries the
  `GGML_OASIS_HTP_SHARED` string, so the build is the shared arm without running it.
- The run script is `scripts/run-night.sh`: one gate hold, hold until 03:00, charger wait, 1 Hz device
  sampler, logcat capture, frame hash check, exit-info, screenshots.

## Conditions at the start

| item | value |
|---|---|
| app start | 03:17:16, inside the 03:00 to 04:00 window |
| battery | level 88, 26.0 C, `AC powered: true`, `status: 2` (charging) |
| charger | plugged for the whole run; the script waited 15 minutes for an unplug and none came |
| screen | `Awake` in all ten preflight samples and in every sampler sample |
| MemAvailable | 10.01 GB at the start, 6.06 GB at the lowest |
| weights | dit sha256 `88cd510c...`, vae sha256 `cd94f87e...`, sizes 2431796992 and 916999424 |
| cli library | `553fbe5c` |
| uptime | 426031 s at the start, 430139 s at the close, no reboot |

Deviation from the W6 run: **the phone was on the charger**. W6 completed on battery (83 to 70
percent over 64 minutes). This run could not unplug it, so the charging condition was not reproduced.

## The run

`activations in shared memory` printed at 03:17:48, so the shared arm was active.

| window | app ms/forward | W7 shell arm | app / shell |
|---|---|---|---|
| f01 T=2 | 1662.8 | 1538.3 | 1.081 |
| f02 T=3 | 2645.2 | 2628.7 | 1.006 |
| f03 T=4 | 3744.2 | 3487.1 | 1.074 |
| f04 T=5 | 4626.3 | 4393.6 | 1.053 |
| f05 T=6 | killed at step 90 of 100 | 5291.0 | - |

The app is 0.6 to 8 percent slower than the shell arm at the same windows, which is the UI process
on top of the same CLI and matches what W7.1 saw.

## Who stopped it

```
timestamp=2026-12-18 03:46:56.584 pid=24836 ... package=com.box.gallery.qwen4
  reason=10 (USER REQUESTED) subreason=21 (FORCE STOP) importance=125
  description=stop com.box.gallery.qwen4 due to from pid 9647 (com.zte.thermald)
timestamp=2026-12-18 03:46:56.601 pid=6787 ... package=de.mm20.launcher2.nightly
  reason=10 (USER REQUESTED) subreason=21 (FORCE STOP) importance=125
  description=stop de.mm20.launcher2.nightly due to from pid 9647 (com.zte.thermald)
```

The app was 29.7 minutes in, at denoise step 90 of 100 of the f05 window. The launcher went 17
milliseconds later, which is the same package sweep shape as the daytime events of W7.2.

## The frames

| frame | hash | W7 shared table |
|---|---|---|
| f00 | `200c66cd3d51a26ffa853d44ab2e0efa` | same |
| f01 | `e06f7ff6828e869edbfb879b70609371` | same |
| f02 | `4bb9cf7872c52303967d53725ef438b7` | same |
| f03 | `40cfb8aaa961429af9f0531a9ecc749a` | same |
| f04 | `b43709bf3f6b65e451a900ac1cf6a0a1` | same |
| f05 to f07 | absent | `91c2d223`, `728b497d`, `74a1ba35` |

Five of eight frames match. Together with W7.2 (three frames) and W10 (eight frames on the CLI) the
shared arm is now confirmed at every frame it reached in the app: 8 hashes are equal in the CLI and 5
of 8 in the app, and the app has never produced a frame that differs.

## Thermal and memory

| item | value |
|---|---|
| sampler samples at 1 Hz | 1552, 03:16:57 to 03:48:20 |
| battery temperature | 26.0 C at the start, 48.0 C at the kill |
| skin sensor peak | 51.7 C |
| vector core sensor peak, median | 104.2 C, 93.4 C |
| CPU0 zone peak | 104.3 C |
| CPU0 frequency median, range | 1113 MHz, 787 to 3629 MHz |
| CPU6 frequency median | 768 MHz |
| DDR sensor peak | 86.1 C |
| MemAvailable lowest | 6.06 GB |
| samples with no CLI pid | 82 at the tail, which is the kill |

The clock profile is the same floor the W10 runs and the W7 record sat on: 1113 MHz on the little
cluster and 768 MHz on the big one, so the throttle state is not what separates the completed W6 run
from this one.

## What this says about the hypothesis

The night window does not stop the sweep. The killer is the same daemon at 03:46 as it is at 16:49,
and the victim list still carries the launcher.

What the night did change is the delay: 29.7 minutes against 4.9 to 16.6 minutes for the four
daytime attempts on the same charger. Every profile in this line now sorts by charger state:

| run | when | charger | stopped by | survived |
|---|---|---|---|---|
| W6 | 03:31 | battery | nothing | 62.5 min, complete |
| W7.1 attempt 1 | 16:38 | charger | thermald | 11.2 min |
| W7.1 attempt 2 | 16:56 | charger | thermald | 16.6 min |
| W7.1 attempt 4 | 17:37 | charger | thermald | 4.9 min |
| W7.1 attempt 6 | 18:01 | charger | thermald | 6.0 min |
| W7.2 retry | 19:06 | battery | system server | 11.5 min |
| W7.3 | 03:17 | charger | thermald | 29.7 min |

The only completed run is the one on battery, and the only night run on the charger was still
stopped. So the open condition is not day against night, it is charger against battery. This attempt
could not test it because the owner left the phone plugged in, and the run had to start inside the
window.

## Outcome

Kill path, as the instruction defines it:

- the surviving frames were pulled and matched: five of eight are bit identical to the W7 shared table,
- the Box change is discarded and the app is frozen at the W6 arm (`8909068`, working tree clean),
- the constraint is recorded: on the charger, the phone's power policy stops this foreground service
  between 5 and 30 minutes, at night as well as in the day.

The one measurement that would close it is the same run on battery inside the night window. That is
a Vibe decision, not this phase's.

## Gate status

```
== NPU gate status 2026-12-18 03:48:57 ==
lock:   HELD project=oasis pid=1057 since=2026-12-18 02:40:24 age=0s src=heartbeat
token:  oasis pid=1057 at=2026-12-18 02:40:24
mem:    MemAvailable=9 GB (9712020 kB)
```

The hold started at 02:40:24 and closed at 03:49:00 with exit 0. The 05:00 to 03:00 span was the
script's own `START_AT` hold, which kept the lock while it waited for the window.

## Incidents and traps

- The phone was charging and could not be unplugged. The script waits 15 minutes and then records
  `ac=true` and continues, which is what happened.
- `dumpsys activity exit-info` shows three earlier native crashes of the same package at 02:08:51,
  02:14:50 and 02:26:17, before this run. Nothing in this phase started the app at those times, and
  the NPU was in use by other projects then, so the likely reading is an app start while another
  session held the device. It is recorded, not diagnosed.
- `dumpsys power` prints `Failed to write while dumping service power: Broken pipe` on this device
  for every sample. It is cosmetic and the `mWakefulness` line still arrives.
- The screenshots were skipped in every attempt because the Oasis screen was not the resumed
  activity: the activity is launched from adb and the owner's launcher keeps the front. The UI record
  for this phase is therefore absent, which the kill path does not require.
