# W7.2: the thermal policy, and one matched retry

W7.1 closed as a blocker: six attempts, four of them force stopped by `com.zte.thermald`, and no
eight frame hash table from the app. This phase asks two questions. What makes that daemon stop the
package, and does the app reach eight frames when the run starts from the conditions that the W6 run
had. The second question is answered: **no**, and the reason is not the thermal daemon this time.

Measured on NX741J (Snapdragon 8 Elite Gen 5, HTP v81), gate project `oasis`, 2026-12-16 18:57 to
19:18. Every device access below is one gate hold.

## Result

| item | outcome |
|---|---|
| task A condition table | done, six runs compared, and the retry fills the one row W7.1 was missing |
| task A trigger | the daemon stops packages in sweeps, not by battery temperature and not by framework status; the trace shows a vector core hotspot that peaks at 101.5 C and the skin at 52.7 C |
| task B retry | ran 11.5 minutes on battery from 39.0 C, produced **three frames whose hashes equal the W7 shared table**, then the system server force stopped the package |
| app acceptance | not reachable on this device today; the app run cannot be held for an hour while the device is in use |
| Box | env back on the W6 arm, committed and pushed as `8909068` |

## Task A: what the daemon does

### The condition table

| run | window | charger | battery at start | battery peak | end | who stopped it | frames |
|---|---|---|---|---|---|---|---|
| W6 (valid) | 03:31:32 to 04:35 | no, 83 to 70 percent | 41.0 C | 49.0 C | completed | nobody | 8 |
| W7.1 attempt 1 | 16:38:28 to 16:49:40 | yes | not sampled | 50.0 C | f03 s037 | `com.zte.thermald` | 3 |
| W7.1 attempt 2 | 16:56:12 to 17:12:46 | yes | not sampled | 50.0 C | f04 s013 | `com.zte.thermald` | 4 |
| W7.1 attempt 4 | 17:37:05 to 17:41:56 | yes | 32.0 C | 43.0 C | f02 s036 | `com.zte.thermald` | 3 |
| W7.1 attempt 6 | 18:01 to 18:07:14 | yes | 37.0 C | 40.0 C | f03 s007 | `com.zte.thermald` | 2 |
| W7.2 retry | 19:06:52 to 19:17:34 | **no**, 80 to 71 percent | 39.0 C | 50.0 C | f03 s042 | **system server, pid 3644** | 3 |

W7.1 did not record the charging state, so the column is inferred: the battery sat at 90 percent at
17:43 while the trace of attempt 4 shows it climbing 32.0 to 43.0 C in five minutes, which a phone on
battery under a 10 W load does not do. The W7.2 retry recorded `AC powered: false` from the first
sample to the last.

### The daemon stops packages in sweeps, and the launcher is a victim too

`dumpsys activity exit-info` for the whole device, not just our package, has 22 force stops whose
description names `com.zte.thermald`, across 14 packages in four events:

| sweep | packages stopped |
|---|---|
| 16:49:40 | 11 including us, YouTube, Signal, Home Assistant, the keyboard, the Play Store |
| 17:07:26 | 4, not us: Google Earth, Tasks, Facebook aura, the launcher |
| 17:41:56 | 3: us, Immich, the launcher |
| 18:07:14 | 2: us, the launcher |

The launcher of this device was force stopped **five times** today; our package four. The daemon is
therefore not judging Oasis. It walks a set of packages that are not in front and stops them, and an
app that holds the SoC for ten minutes sits at the top of that set.

The framework is not the actor. `dumpsys thermalservice` reported `Thermal Status: 0` before every
attempt, and pinning it with `cmd thermalservice override-status 0` changed nothing in W7.1. The
vendor configuration on a readable path, `/vendor/etc/thermal-engine.conf`, only throttles: on
`skin-msm-therm` it lowers the CPU clusters from 37 C and the CDSP from 46 C, and it dims the panel
from 55 C. It has no action that stops a process. `com.zte.thermald` (pid 9647) keeps its own policy
where the shell cannot read it.

### The trace, one sample per second

W7.1 took its samples with twelve adb calls per loop, which lost seven of eight of them. This phase
runs a one second sampler on the device instead, so the retry has 652 samples over 12.5 minutes:

| time | battery | skin | nsphvx | nsphmx | ddr | cpu0 zone | cpu0 | cpu6 |
|---|---|---|---|---|---|---|---|---|
| 19:05:45 idle | 39.0 | 40.3 | 43.6 | 43.6 | 45.5 | 47.3 | 1785 MHz | 883 MHz |
| 19:06:52 run starts | 39.0 | 40.9 | 79.5 | 72.6 | 66.4 | 71.3 | 1785 | 1497 |
| 19:09:02 | 43.0 | 47.9 | 88.8 | 83.4 | 78.7 | 81.4 | 1670 | 768 |
| 19:11:16 | 46.0 | 50.1 | 87.6 | 77.2 | 74.1 | 74.8 | 1113 | 768 |
| 19:17:12 | 49.0 | 52.6 | 83.8 | 79.5 | 76.0 | 76.8 | 1113 | 768 |

The vector core sensor peaks at **101.5 C**, sits between 83 and 96 C for the whole run, and the DDR sensor follows it to 79.1 C. The CPU0 zone reaches 85.3 C. The skin
crosses the 50 C line that the vendor config uses for its last two CPU steps, and the clock follows:
cpu0 falls from 1.79 to 1.11 GHz and cpu6 from 1.50 to 0.768 GHz. The battery reaches 49 C eleven
minutes in, and the package dies 80 seconds later, but a 32.0 C start also died in five minutes, so
the battery temperature is not the trigger.

### Trigger isolation

| candidate | verdict |
|---|---|
| battery temperature threshold | no: 32.0 C start was stopped in 4.9 minutes |
| framework thermal status | no: pinned to 0, the package still died, and it reads 0 in every dump |
| vendor thermal-engine action | no: that config throttles clocks and the panel, it has no kill action |
| our package specifically | no: the launcher and 13 other packages were stopped the same way |
| new APK install | no: the package was installed several times before the W6 run too, and that run finished |
| charger connected | open: W6 ran on battery, every W7.1 attempt ran on the charger, and the W7.2 retry ran on battery and still died |
| day or night policy | open, and the strongest candidate left: ZTE's `powertracker` decision dump carries explicit `isKillableApp at night` and `at daytime` branches, the W6 run happened at 03:31, and every daytime attempt died |

The retry settles what it can. It matched the W6 charging state and start temperature, and it still
died, so the charging state alone does not explain the difference and the phase cannot separate the
remaining two candidates without either a nighttime run or a reboot. The instruction leaves the
reboot to the owner; if the owner reboots, the retry after it is the direct test of the accumulating
state hypothesis and belongs in the next report.

## Task B: the matched retry

Conditions, all recorded: battery `AC powered false` from 19:03 to 19:17, start 39.0 C, screen awake
in every sample, Oasis screen started, memory freed to 8.4 GB before the start, no thermal framework
override, APK md5 `83159aa8`, CLI md5 `553fbe5c` (the W7 branch build, output neutral with the W6
env as the host short run showed).

One deviation, stated up front: the **time band**. The W6 run was at 03:31 and this retry at 19:06,
because a nighttime window is 8.5 hours away and the device would be idle until then. The band is one
of the two candidates the diagnosis could not exclude, so this retry does not test it; it tests the
other one.

### What the run produced

| frame | hash | W7 shared table |
|---|---|---|
| f00 | `200c66cd3d51a26ffa853d44ab2e0efa` | equal |
| f01 | `e06f7ff6828e869edbfb879b70609371` | equal |
| f02 | `4bb9cf7872c52303967d53725ef438b7` | equal |
| f03 to f07 | absent | the package was stopped in window f03 step 42 |

Three frames of eight, each bit identical to the shell arm of W7. That is the partial match the
instruction asks for, and it says the app pipeline is correct under the shared buffer: the same
binary, the same env, the same frames, on the path that failed to produce any frame table in W7.1.

| window | app ms/forward | W7 shell ms/forward | ratio |
|---|---|---|---|
| f01 T=2 | 1739.5 | 1538.3 | 1.131 |
| f02 T=3 | 3036.2 | 2628.7 | 1.155 |

The app is 13 to 16 percent slower than the shell arm here, where W7.1 attempt 6 measured 1.048 and
0.982. The difference is the clock: this run started from a device that had been working all evening,
cpu0 dropped to 1.11 GHz in the third minute, and the shell numbers come from a cool device at
1.79 GHz.

### The stop

```
timestamp=2026-12-16 19:17:34.190 pid=14718 process=com.box.gallery.qwen4
reason=10 (USER REQUESTED) subreason=21 (FORCE STOP) status=0
importance=125 pss=0.00 rss=245MB description=stop com.box.gallery.qwen4 due to from pid 3644 (system) state=empty
```

Not `com.zte.thermald` this time: the caller is the system server, which is where ZTE runs its power
optimizer (`powertracker`, whose dump shows the per uid kill decision test). So two different ROM
policies stop this app, and both of them look at the same thing, a package that holds the SoC while
it is not the app in front.

Memory is not the cause: MemAvailable never fell below 3.97 GB, the CLI swapped 0 kB, and the memory
came back to 7.7 GB within a minute of the stop.

## What the phase changed in Box

The app returns to the configuration that completed at W6, `codex/oasis-app` commit `8909068`: the
two env lines `GGML_OASIS_HTP_SHARED` and `GGML_HEXAGON_HOSTBUF` are gone and the five frozen values
stay. The shipped CLI stays the W7 build, because the host short run in W7.1 showed it is output
neutral with the W6 env, so the app then reproduces the W6 bit exact table again. The APK was not
rebuilt, because the run it would be verified by cannot happen today; the next app phase rebuilds it
with the revert in place.

## Gate status

Last hold of the phase, the retry:

```
== NPU gate status 2026-12-16 19:18:07 ==
lock:   HELD project=oasis pid=55173 since=2026-12-16 19:03:36 age=1s src=heartbeat
token:  oasis pid=55173 at 2026-12-16 19:03:36
mem:    MemAvailable=7 GB (7778676 kB)
```

No run exited 74, no reboot (uptime 311844 s at the start of the phase, 315882 s at the close, checked at 20:04), battery
80 to 71 percent, 39.0 to 50.0 C.

## Incidents and traps

- The first gate call of the retry used `--min-mem 7` and sat in the gate's own wait while the owner's
  app held 4 GB. The W6 precedent applies: the gate is called with `--min-mem 2` and the script does
  the wait, because the script is the only place that can free memory. The waiting wrapper was killed
  and its lock released after the holder pid was confirmed dead.
- The gate wrapper buffers its own output when its stdout is a file, so a wait looks like a hang.
  Read the per arm logs in the output directory instead of the wrapper log.
- `tail -c +N` on the app log is the wrong way to follow a run that truncates its log: the offset
  overshoots and every progress line reads empty. The W7.1 wrapper greps the whole file and is
  correct.

## To resume

The app cannot hold the SoC for an hour while the device is in use. Two routes: run the eight frames
at night, from 38 C or below, on battery, with the screen awake, or give this package an owner side
exemption from the power policy. Nothing inside the app or the CLI prevents a package level force
stop.
