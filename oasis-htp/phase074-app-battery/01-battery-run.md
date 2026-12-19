# W7.4: the battery app run with the shared activation buffer

The previous night's attempt (03:00 window) did not run: the phone stayed on the charger. The owner
then removed the start-time window on 2026-12-19 ("start now"). This report covers that immediate
issue: the one valid battery trial, 12:51:36 to 13:14:26.

Result: **kill path**. The shared-on app ran on battery (AC powered false, level 79 at the start) for
22.8 minutes and the system power daemon `com.zte.thermald` force stopped it at 13:14:26.940, in the
middle of frame f05. The five frames that exist (f00 to f04) are bit identical to the W7 shared
table. The Box change is discarded and the app stays on the W6 arm.

## The one valid trial: run5

Env: the W7 shared activation arm. APK `app-w74c.apk`, 249487075 bytes, md5
`d95e84cef8790f197f2b6bbaf35f4048` (v53 debug build, `GGML_OASIS_HTP_SHARED=1` and
`GGML_HEXAGON_HOSTBUF=1` in `classes9.dex`), CLI `liboasis_cli.so` md5
`553fbe5c8bfb96757339e6fb10e46a14`. 8 frames, 100 steps, seed 1234, same action sequence.

## Start conditions at 12:51

| item | value |
|---|---|
| **AC powered** | **false** (`status 3`, Discharging) |
| **battery level** | **79 percent** (80 at 12:48:42, 79 at the 12:51:35 final check) |
| battery temperature | 31.0 C |
| screen | `Awake` in all ten preflight samples, wake watchdog 1 Hz since 12:48:11 |
| MemAvailable | 8358036 kB at the am start; lowest 5111060 kB |
| uptime | 548886.73 s at 12:48:04; 550614 s at the end (no reboot) |
| gate | ACQUIRE project=oasis pid=30319 at 12:47:59, RELEASE 13:16:59 |

Start time: 12:51:36. The owner removed the 03:00 to 04:00 window, so this is a daytime run; the
day/night difference was already denied in W7.3.

## Connection and charger

- The tailnet serial `100.108.106.81:5555` was offline at the start (tailscale status: last seen
  6h ago, ping lost). All gate calls this day used `NPU_ADB_SERIAL=192.168.55.12:5555`, the USB
  tether serial of the same phone (serialno 324753221196, model NX741J). Other sessions also used
  that serial.
- The phone was on AC at the 11:04 probe. The owner removed the charger: ac=false at 11:19:45. At
  12:14 the charger was connected again (run3 waited until ac=false at 12:20:37), and at the final
  check 12:23:48 ac=true again, so run3 recorded NOT RUN. The charger was removed again; from
  12:26 the phone was on battery through the end of run5.

## The run

| time | event |
|---|---|
| 12:48:11 | wake watchdog started; preflight 10 of 10 Awake |
| 12:48:42 | `AC powered: false  status: 3  level: 80  temperature: 290` |
| 12:50:58 | APK install Success (v53 debug shared-on) |
| 12:51:35 | final check `ac=false level=79 battery 310`; MemAvailable 8802328 kB |
| 12:51:36 | `am start ... OasisActivity --ei frames 8 --ei steps 100 --ez autostart true` |
| 12:52:08 | `oasis: activations in shared memory` |
| 12:52:24 | t=10s frames=1 cli=25707 app=25614 wake=Awake, progress f01/07 s024/100 |
| 13:11:07 | t=720s frames=4, progress f04/07 s071/100 |
| 13:14:26.940 | `com.zte.thermald` force stops the app |
| 13:16:05 | last sampler sample |
| 13:16:55 | script ends; gate RELEASE 13:16:59 |

App windows (ms/forward): f01 1696.1, f02 2639.1, f03 3804.9, f04 4642.9. For scale, W7.3 on the
charger was 1662.8 / 2645.2 / 3744.2 / 4626.3. The app is on the same speed as W7.3.

The 1 Hz clock median is 1113 MHz on cpu0 and 768 MHz on cpu6, the same floor as W7.3 and W10.

## Frames

| frame | run5 md5 | W7 shared table |
|---|---|---|
| f00 | `200c66cd3d51a26ffa853d44ab2e0efa` | same |
| f01 | `e06f7ff6828e869edbfb879b70609371` | same |
| f02 | `4bb9cf7872c52303967d53725ef438b7` | same |
| f03 | `40cfb8aaa961429af9f0531a9ecc749a` | same |
| f04 | `b43709bf3f6b65e451a900ac1cf6a0a1` | same |
| f05 to f07 | absent (f05 reached step 11 of 100) | `91c2d223`, `728b497d`, `74a1ba35` |

Five of eight. Every frame that exists matches. The device md5 and the pulled files agree.

## Who stopped it

From `dumpsys activity exit-info` at the close (pid 25614):

```
timestamp=2026-12-19 13:14:26.940 pid=25614 package=com.box.gallery.qwen4
process=com.box.gallery.qwen4 reason=10 (USER REQUESTED) subreason=21 (FORCE STOP) status=0
importance=100 pss=0.00 rss=272MB description=stop com.box.gallery.qwen4 due to from pid 9647 (com.zte.thermald)
```

This time the kill did not sweep other packages: the full exit-info (48728 lines) has only this one
entry at 13:14:26. In W7.3 the launcher was stopped 17 ms after the app. Run5 stopped at 22.8
minutes; W7.3 (on the charger) stopped at 29.7 minutes.

## Temperature comparison (the requested check)

| sensor | W7.3, charger, killed at 29.7 min | W7.4 run5, battery, killed at 22.8 min | delta |
|---|---|---|---|
| skin peak | 51.7 C | 54.7 C | +3.0 |
| skin median | 50.3 C | 51.0 C | +0.7 |
| cpu0 zone peak | 104.3 C | 103.5 C | -0.8 |
| cpu0 zone median | 77.9 C | 78.3 C | +0.4 |
| vector core (nsphvx) peak | 104.2 C | 103.1 C | -1.1 |
| vector core median | 93.4 C | 91.1 C | -2.3 |
| ddr peak | 86.1 C | 81.1 C | -5.0 |
| battery peak | 48.0 C | 51.0 C | +3.0 |
| battery median | 46.0 C | 47.0 C | +1.0 |
| battery at start | 26.0 C | 31.0 C | +5.0 |

Run5 was hotter at the skin and the battery (above the W7.3 kill peaks), the same at the cpu0 zone
and vector core (within a degree), cooler at ddr, and it was killed at 22.8 minutes. So the battery
run did not complete above the W7.3 peaks, and a simple "above these temperatures it completes"
reading is not supported. With this battery run the charger-direct hypothesis is also gone. What the
trace shows is a stop at the same hot-spot level whether the phone is charged or not. The per-second
temperature trace is in `artifacts/run5-trace-1hz.txt` and the 30 s table in
`artifacts/run5-temperature-30s.tsv`.

## Memory

| item | value |
|---|---|
| 1 Hz samples | 1209, 12:51:16 to 13:16:05 |
| MemAvailable start, lowest, end | 8358036, 5111060, 10085564 kB |
| battery level start, end | 79, 62 percent |
| VmSwap | not read (the sampler has no swap field in this run) |
| reboot | none (uptime 548886 to 550614 s) |

## Gate status

```
== NPU gate status 2026-12-19 12:48:04 ==
lock:   HELD project=oasis pid=30319 since=2026-12-19 12:47:59 age=1s src=heartbeat
token:  oasis pid=30319 at=2026-12-19 12:47:59
mem:    MemAvailable=8 GB (8642220 kB)
```

```
== NPU gate status 2026-12-19 13:16:52 ==
lock:   HELD project=oasis pid=30319 since=2026-12-19 12:47:59 age=0s src=heartbeat
token:  oasis pid=30319 at=2026-12-19 12:47:59
mem:    MemAvailable=9 GB (10095880 kB)
```

Audit: ACQUIRE project=oasis pid=30319 12:47:59, RELEASE project=oasis pid=30319 13:16:59.

## Setup path and invalid attempts

This phase took several tries before a valid shared-on battery start. They are recorded so that the
trial count is clear. A concurrent Phase 82 build kept changing the Box app under us, and a missing
per-second wake caused an ANR. None of these produced a W7.4 result.

| attempt | time | installed app | what happened |
|---|---|---|---|
| 1 | 11:24:04 | v52 Phase 82 release, W6 arm | our app-w73.apk (v51) install was rejected (`INSTALL_FAILED_VERSION_DOWNGRADE`, current 52). The installed v52 has no `GGML_OASIS_HTP_SHARED` string (checked in its dex). CLI did not come up (screen dozing). Aborted 11:28. Invalid |
| 2 | 11:56:31 | v53 Phase 82 release, W6 arm | rebuilt v52 debug shared APK (md5 2e52d2a0) was rejected, current 53. v53 also has no shared string. Aborted 11:57. Invalid |
| 3 | 12:23:48 | v53 debug shared | install Success 12:23:11 (md5 d95e84ce). The final check found `ac=true` (the charger came back during the install) -> NOT RUN, exit 9. No app start |
| 4 | 12:32:42 | v53 debug shared | shared line printed, f00 matched. Screen dozed; startup 63 s; system ANR `reason=6` at 12:33:45.594 ("failed to complete startup") |
| 5 | 12:51:36 | v53 debug shared | the valid trial above; thermald kill at 13:14:26.940 |

Fixes after attempt 1 and 2: we checked the installed version and rebuilt at the current versionCode
with our shared env (the main worktree carried OasisRunner.kt plus the Phase 82 changes). Fix after
attempt 4: a 1 Hz host-side `KEYCODE_WAKEUP` watchdog for the whole script, the W6 way (runs 1 and 4
only woke the screen every 10 s; on battery the stay-on flag does not apply). Attempt 3 was the
charger changed by the owner while the install ran.

## Outcome

- Kill path: surviving frames pulled and matched (5 of 8, all equal to the W7 shared table).
- The Box shared-on change is discarded. `OasisRunner.kt` is back at `7bc623a` (W6 arm for Oasis).
  The v53 release APK that was on the phone before this phase (Phase 82 clean build) was reinstalled
  at 13:26 (Success), so the device is back on the W6 arm.
- The battery condition is tested: a battery run, on the shared arm, was stopped by the same
  `com.zte.thermald` at 22.8 minutes with the same five hashes.
- The acceptance decision is Vibe's.
