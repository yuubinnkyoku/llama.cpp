# W7.4: the night app run on battery (NOT RUN)

The last uncontrolled condition of W7 was the charger: the only completed app run (W6) ran on
battery, every charger run was stopped by the power policy. This phase reserved one night window for
that condition. It did not run: the phone was on AC power for the whole window.

The instruction says that when the battery condition is not met the run is not made. So this is the
"not run" outcome. No frame was produced, no app start happened, and the Box tree is back on the W6
arm.

## What was prepared

- `OasisRunner.kt` again carried the two W7.1 env lines (`GGML_OASIS_HTP_SHARED=1`,
  `GGML_HEXAGON_HOSTBUF=1`), reapplied from `4ce4487` without a commit. The APK is the same
  `app-w73.apk` the W7.3 attempt used: 255529728 bytes, md5
  `83159aa83308c5bf76b2aee39b43f4c4`, packaged `liboasis_cli.so` md5
  `553fbe5c8bfb96757339e6fb10e46a14` (the W7 CLI). No rebuild.
- `scripts/run-battery.sh` is `run-night.sh` plus a start gate. It holds the gate from 02:39 to
  03:00, wakes and preflights the screen, then requires `AC powered: false`, level at or above 70,
  MemAvailable at or above 7 GB, and a battery at or below 41.0 C. It aims at the W6 start minute
  03:31, repeats the charger and level checks just before the start, and if the charger is still
  connected at 03:50 it records NOT RUN and exits 9 without touching the app. On battery the wake
  state is nudged every 10 s, as W6 did.
- The gate hold was one call: ACQUIRE 02:39:20 pid 6913, release 03:59:32. No app run is inside it.

## The window, in order

| time | event |
|---|---|
| 02:35:14 | first gate call left with 76 (see Incidents); no script ran |
| 02:37:20 | after `adb connect`, gate status shows the device again |
| 02:39:20 | gate ACQUIRE project oasis pid 6913 |
| 02:39:38 | `hold until 03:00:00 for the night window` |
| 03:00:14 | window open |
| 03:00:22 to 03:00:54 | preflight, 10 of 10 samples `Awake` |
| 03:00:58 | `battery at start   AC powered: true   status: 2   level: 90   temperature: 270   Charging state: 0` |
| 03:01:01 | `conditions at 03:01:01: ac=true level=90` |
| 03:01:02 to 03:49:26 | 102 polls of the charger, every 20 to 30 s; every one `ac=true level=90` |
| 03:50:16 | `NOT RUN: still charging at 03:50:00, no unplug` |
| 03:59:32 | gate RELEASE project=oasis pid=6913 |

## Start conditions at the window

| item | value |
|---|---|
| window | 03:00:14 open; the conditions were read at 03:00:58, 03:01:01 |
| **AC powered** | **true** (status 2, charging; Charging state 0) |
| **battery level** | **90 percent** |
| battery temperature | 27.0 C |
| screen | `Awake` in all ten preflight samples |
| MemAvailable | 10396636 kB (9 GB) at the 02:39:29 gate status |
| uptime | 512369.66 s at 02:39:28 |

The charge state did not change until the deadline: the 03:01:01 condition line and all 102 charger
polls from 03:01:02 to 03:49:26 returned `ac=true level=90`. Because the charger gate came first, the memory wait, the cool wait and
the deployment checks never ran, and the app was never launched.

## Result

- App starts: 0. Frames: 0. Hash comparison: not applicable (no frame).
- Exit: the script wrote `NOT RUN: still charging at 03:50:00, no unplug` to
  `run/not-run.txt` and exited 9. GATE_RC=9.
- The Box change is discarded: `OasisRunner.kt` is again identical to `8909068` (W6 arm). The
  instruction commits the shared arm only on a completed run.
- Trial count for this phase: one reserved night, zero app runs. No retry follows, per the
  one-attempt rule.

## Gate status

```
== NPU gate status 2026-12-19 02:39:29 ==
lock:   HELD project=oasis pid=6913 since=2026-12-19 02:39:19 age=1s src=heartbeat
token:  oasis pid=6913 at=2026-12-19 02:39:19
mem:    MemAvailable=9 GB (10396636 kB)
```

```
== NPU gate status 2026-12-19 03:50:31 ==
lock:   HELD project=oasis pid=6913 since=2026-12-19 02:39:19 age=7s src=heartbeat
token:  oasis pid=6913 at=2026-12-19 02:39:19
mem:    端末到達不能（adbを確認）
```

Audit log of this hold:

```
[2026-12-19 02:39:20] ACQUIRE project=oasis pid=6913 ownerid=6913.1797615487
...
[2026-12-19 03:59:32] RELEASE project=oasis pid=6913
[2026-12-19 03:59:33] ACQUIRE project=tq1_0 pid=7303 ownerid=7303.1797615587
```

## Memory and clock trace

None. The 1 Hz device sampler is started only after the start conditions pass, so it never ran. The
only memory reading is the 10396636 kB in the gate status above; the battery temperature is the
27.0 C read at 03:00:58.

## Incidents and traps

- **Tailnet adb transport dropped while idle.** The first gate call (ACQUIRE 02:33:07) ended at
  02:35:14 with exit 76 `GATE_MEM_LOW: 端末到達不能のまま60秒経過のため断念`: the gate's `mem_kb`
  got nothing for six tries. The script was never called, so no trial was spent. `adb connect
  100.108.106.81:5555` at 02:37 restored the serial and the reissued call acquired at 02:39:20.
  The tailnet serial had been idle since the last use; this is the trap the
  instruction names for multiple serials. `NPU_ADB_SERIAL` was set on every gate call.
- **The same drop hit the end of the hold.** The gate status at 03:50:31 printed
  `端末到達不能`, and the exit trap's three adb calls took about nine minutes. GATE_RC=9 arrived at
  03:59:35 and the audit RELEASE at 03:59:32. So a status read taken right after the NOT RUN line may
  still show the lock held; the audit is the truth. A gate `status` call issued at this time hung
  for the same reason and is not used as evidence.
- The scheduler's per-second `dumpsys power` cosmetic `Broken pipe` message appeared, as in W7.3.
- The Box working tree carries modifications to unrelated files (`build.gradle.kts`,
  `gradle.properties`, `LLMInference.cpp`) made by another job after 01:58; I did not touch them.
  `OasisRunner.kt` itself has no diff to `8909068`.

## Outcome for Vibe

The W7.4 condition could not be tested: the phone stayed on the charger from 03:00 to 03:50 and the
script correctly did not run. The result is NOT RUN. No W7 acceptance is changed; the app stays on
the W6 arm (`8909068`). Whether to reserve another night or accept the constraint record is a Vibe
decision.
