# W5.1: same-session paired speed test and adoption decision input

- Branch: `codex/llada-w0-arch`; base `ba5403d6b`; date 2026-12-22.
- W5 quality gate is reused unchanged: k5 PASS. No quality rerun, no k4/k6, no
  ggml/core/hexagon changes.
- **DSH verdict against the pre-frozen criterion: DO NOT ADOPT Stage B.**
  The measured median paired wall improvement is **+0.456%**, below the required
  +3%. The same-session k5 wall median is **28,710 ms**, above the 25,000 ms target.
  Task B was therefore not started. `07-production-preset.md` and the Box fork are
  unchanged.
- Actual device transport serial: `100.108.106.81:5555` (Tailscale, online). The usual
  `192.168.55.12:5555` was unreachable after the overnight gap; gate-wrapped `adb
  connect` to that address failed. Board `ro.serialno=324753221196`; model `NX741J`.

## 1. Pre-frozen criterion and result

> 採用条件: ペア差のwall中央値改善が +3% 以上
> 25秒目標: 同session絶対値のk5 wall中央値で判定

| requirement | measured | result |
| --- | ---: | --- |
| median per-pair wall improvement | **+0.456%** (median +85 ms) | **FAIL**, below +3% |
| round 1 pair median wall improvement | +0.456% | fail |
| round 2 pair median wall improvement | +1.415% | fail |
| sensitivity, excluding the one per-forward outlier pair | 0.000% | fail |
| same-session k5 wall median | **28,710 ms** | **25 s target FAIL** |
| same-session off wall median | 29,215 ms | control |
| median per-pair internal improvement | +3.576% | not the adoption criterion |
| positive wall-improvement pairs | 8 of 16 | no consistent direction |

The decision is negative under the criterion fixed before the run. Mean wall
improvement was +1.904% (skewed by the best pair), but the criterion is the median.
The full 16-pair distribution was min -3.868%, median +0.456%, max +10.199%. No
threshold rescaling or post-hoc selection was applied. Excluding the one per-forward
outlier is a sensitivity only and gives a 0.000% median, so the verdict is unchanged.

The W5 "25 s achieved / -34%" claim is not reproduced. W5 compared different gate
sessions. This W5.1 experiment compares both arms interleaved in one gate session and
shows only a noise-level wall difference.

## 2. Execution

- One `gate with --project llada --min-mem 7` session: acquired 2026-12-22 15:42:47,
  released after the 32-run command at 16:01; command exit 0.
- Script `scripts/52-w51-paired-speed-20261222.sh`; gate log
  `evidence/w5.1-20261222/logs/w5.1_20261222_1544_gate-paired-speed.log`.
- Conditions (both arms): IQ4_XS, s32 (block32, steps160), c192, ub160, ngl33,
  algorithm4, greedy, temp0, seed1234, `--diffusion-early-stop`.
  `off` = Stage A only (current preset). `k5` = Stage A plus
  `--diffusion-step-early-stop 5`.
- Common probe SHA256 `00151e7b88c1696e296f2dacb2f1123984942fe13532dcf1f600a52c4a7e5229`.
- Order is exactly counterbalanced:
  - round 1, prompts math,code,chat,math2,explain1,dialogue2,code2,knowledge1:
    per prompt **off -> k5**;
  - round 2, same prompt order: per prompt **k5 -> off**.
- 32 runs = 8 prompts x 2 arms x 2 rounds. All 32 `rc=0`, max `peak_swap_kb=0`.
- Gate status sampled inside the measurement gate (also see the full log):
  ```
  == NPU gate status 2026-12-22 15:42:49 ==
  lock:   HELD project=llada pid=1580 since=2026-12-22 15:42:47 age=0s src=heartbeat
  token:  llada pid=1580 at=2026-12-22 15:42:47
  mem:    MemAvailable=9 GB (9660608 kB)
  ...
  == NPU gate status 2026-12-22 16:01:09 ==
  lock:   HELD project=llada pid=1580 since=2026-12-22 15:42:47 age=0s src=heartbeat
  token:  llada pid=1580 at=2026-12-22 15:42:47
  mem:    MemAvailable=9 GB (10372936 kB)
  ```
- Hash anchors: all 16 off runs equal the W4.1 Stage A-on hash for their prompt
  (16/16); all 16 k5 runs equal the W5 k5 hash (16/16); both rounds have equal hashes
  for all prompts. `n_forward` also equals the two references for 16/16 runs of each arm.
  Thus the arms are the same configurations as the anchors and the outputs are
  reproducible despite timing drift.

## 3. All 32 measurements

`internal` is the probe's `total time`, `wall` is device wall time. `ms/fwd` is
`internal_ms / n_forward`. Hash prefix is the first 16 hex characters; the full hash
is in the validation JSON.

| # | round | prompt | arm | wall ms | internal ms | fwd | ms/fwd | hash prefix |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | math | off | 18640 | 12412.46 | 96 | 129.30 | dbb36f69729a100d |
| 2 | 1 | math | k5 | 18470 | 11876.96 | 77 | 154.25 | dbb36f69729a100d |
| 3 | 1 | code | off | 26630 | 20417.62 | 129 | 158.28 | 3400c9127ea23407 |
| 4 | 1 | code | k5 | 27660 | 19752.45 | 123 | 160.59 | 07fd04f0b4a7ffaa |
| 5 | 1 | chat | off | 23610 | 15729.68 | 96 | 163.85 | 9fc36896fabf3928 |
| 6 | 1 | chat | k5 | 22560 | 15422.63 | 93 | 165.83 | 9fc36896fabf3928 |
| 7 | 1 | math2 | off | 29710 | 21495.78 | 129 | 166.63 | c51fd30882d36947 |
| 8 | 1 | math2 | k5 | 26680 | 18433.22 | 110 | 167.57 | ac1388e1298087a7 |
| 9 | 1 | explain1 | off | 28720 | 21451.99 | 129 | 166.29 | 1dbf048f2d3ab5a5 |
| 10 | 1 | explain1 | k5 | 29760 | 22187.26 | 129 | 171.99 | 1dbf048f2d3ab5a5 |
| 11 | 1 | dialogue2 | off | 30840 | 22188.30 | 129 | 172.00 | 3603105886ce61ce |
| 12 | 1 | dialogue2 | k5 | 30840 | 21815.07 | 128 | 170.43 | 3603105886ce61ce |
| 13 | 1 | code2 | off | 31860 | 22654.60 | 129 | 175.62 | f7a3d8ea362090e7 |
| 14 | 1 | code2 | k5 | 30820 | 21421.55 | 122 | 175.59 | 552cde15cadb74de |
| 15 | 1 | knowledge1 | off | 20470 | 10925.00 | 64 | 170.70 | 68f6ac0ac10ca01b |
| 16 | 1 | knowledge1 | k5 | 20570 | 11195.69 | 64 | 174.93 | 68f6ac0ac10ca01b |
| 17 | 2 | math | k5 | 23560 | 13709.25 | 77 | 178.04 | dbb36f69729a100d |
| 18 | 2 | math | off | 25670 | 16925.24 | 96 | 176.30 | dbb36f69729a100d |
| 19 | 2 | code | k5 | 30800 | 21828.13 | 123 | 177.46 | 07fd04f0b4a7ffaa |
| 20 | 2 | code | off | 31810 | 22746.65 | 129 | 176.33 | 3400c9127ea23407 |
| 21 | 2 | chat | k5 | 25650 | 16167.84 | 93 | 173.85 | 9fc36896fabf3928 |
| 22 | 2 | chat | off | 25640 | 16845.86 | 96 | 175.48 | 9fc36896fabf3928 |
| 23 | 2 | math2 | k5 | 33000 | 21144.42 | 110 | 192.22 | ac1388e1298087a7 |
| 24 | 2 | math2 | off | 35020 | 24245.45 | 129 | 187.95 | c51fd30882d36947 |
| 25 | 2 | explain1 | k5 | 36100 | 24298.83 | 129 | 188.36 | 1dbf048f2d3ab5a5 |
| 26 | 2 | explain1 | off | 36070 | 24202.87 | 129 | 187.62 | 1dbf048f2d3ab5a5 |
| 27 | 2 | dialogue2 | k5 | 36120 | 24059.59 | 128 | 187.97 | 3603105886ce61ce |
| 28 | 2 | dialogue2 | off | 36030 | 24287.98 | 129 | 188.28 | 3603105886ce61ce |
| 29 | 2 | code2 | k5 | 35030 | 23142.47 | 122 | 189.69 | 552cde15cadb74de |
| 30 | 2 | code2 | off | 36050 | 24080.33 | 129 | 186.67 | f7a3d8ea362090e7 |
| 31 | 2 | knowledge1 | k5 | 23680 | 12198.71 | 64 | 190.60 | 68f6ac0ac10ca01b |
| 32 | 2 | knowledge1 | off | 23680 | 12193.85 | 64 | 190.53 | 68f6ac0ac10ca01b |

## 4. Pair differences

`wall gain % = (off - k5) / off * 100`. `PF diff %` is the paired relative difference
of per-forward time (`k5/off-1`). All 16 pairs (one per prompt per round):

| r | prompt | wall off | wall k5 | wall gain ms | wall gain % | internal gain % | fwd saved | PF off | PF k5 | PF diff % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | math | 18640 | 18470 | 170 | 0.912 | 4.314 | 19 | 129.30 | 154.25 | 19.297 |
| 1 | code | 26630 | 27660 | -1030 | -3.868 | 3.258 | 6 | 158.28 | 160.59 | 1.461 |
| 1 | chat | 23610 | 22560 | 1050 | 4.447 | 1.952 | 3 | 163.85 | 165.83 | 1.211 |
| 1 | math2 | 29710 | 26680 | 3030 | 10.199 | 14.247 | 19 | 166.63 | 167.57 | 0.565 |
| 1 | explain1 | 28720 | 29760 | -1040 | -3.621 | -3.428 | 0 | 166.29 | 171.99 | 3.428 |
| 1 | dialogue2 | 30840 | 30840 | 0 | 0.000 | 1.682 | 1 | 172.00 | 170.43 | -0.914 |
| 1 | code2 | 31860 | 30820 | 1040 | 3.264 | 5.443 | 7 | 175.62 | 175.59 | -0.017 |
| 1 | knowledge1 | 20470 | 20570 | -100 | -0.489 | -2.478 | 0 | 170.70 | 174.93 | 2.478 |
| 2 | math | 25670 | 23560 | 2110 | 8.220 | 19.001 | 19 | 176.30 | 178.04 | 0.986 |
| 2 | code | 31810 | 30800 | 1010 | 3.175 | 4.038 | 6 | 176.33 | 177.46 | 0.643 |
| 2 | chat | 25640 | 25650 | -10 | -0.039 | 4.025 | 3 | 175.48 | 173.85 | -0.929 |
| 2 | math2 | 35020 | 33000 | 2020 | 5.768 | 12.790 | 19 | 187.95 | 192.22 | 2.273 |
| 2 | explain1 | 36070 | 36100 | -30 | -0.083 | -0.396 | 0 | 187.62 | 188.36 | 0.396 |
| 2 | dialogue2 | 36030 | 36120 | -90 | -0.250 | 0.940 | 1 | 188.28 | 187.97 | -0.166 |
| 2 | code2 | 36050 | 35030 | 1020 | 2.829 | 3.895 | 7 | 186.67 | 189.69 | 1.620 |
| 2 | knowledge1 | 23680 | 23680 | 0 | 0.000 | -0.040 | 0 | 190.53 | 190.60 | 0.040 |

Aggregates over the 16 pairs: wall gain median **+0.456%** / +85 ms (mean +1.904% /
+571.875 ms; min -3.868%; max +10.199%); internal gain median **+3.576%** (mean
+4.328%, min -3.428%, max +19.001%); 8/16 pairs favor k5, 8/16 favor off.

## 5. Reproducibility and drift

The device became much slower in round 2, for both arms. This is a real
within-session state change, not an arm effect.

| arm | wall median r1 | wall median r2 | median r2-r1 wall | mean r2-r1 wall | median r2-r1 internal |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 27,675 | 33,415 | +17.351% | +19.361% | +11.511% |
| k5 | 27,170 | 31,900 | +16.120% | +17.937% | +9.903% |

- Pair-gain sign agreed between rounds for only **4 of 8 prompts** (math, math2,
  explain1, code2); code, chat, dialogue2, knowledge1 changed sign or became zero.
- The per-round pair median wall gains were +0.456% (r1) and +1.415% (r2); both fail
  the +3% criterion. The means were +1.356% and +2.453%.
- This is why the paired diffs are the primary result and why the absolute same-session
  k5 median (28,710 ms) exceeds 25 s. The control arm's absolute median is also high
  (29,215 ms), so the absolute miss is not a hidden baseline mismatch; both absolute
  values reflect device state. The paired result still fails.

## 6. Per-forward time and forward reduction

- Per-run median `internal/forwards`: off **175.547 ms**, k5 **175.260 ms**
  (-0.16%). The paired per-forward difference has median **+0.814%**, mean +2.023%,
  range -0.929% to +19.297%.
- The single big outlier is round-1 math: 129.30 ms/fwd (off) vs 154.25 (k5),
  +19.297%. Excluding that pair gives 15-pair median +0.643% and mean +0.872%.
  All other pairs are within roughly -0.9% to +3.4%. Thus the same-session data mostly
  closes the 20% per-forward gap claimed in W5. That gap is not a Stage B effect and
  should not be attributed to the k5 arm.
- Aggregate `sum(internal)/sum(forward)`: off 173.587 ms, k5 176.509 ms (+1.683%);
  reported for completeness. The per-run median and paired median above are the
  like-for-like comparisons.
- Forward counts: off total 1,802 (two rounds x 8 prompts x 901), k5 total 1,692
  (two rounds x 846). Reduction = 110 forwards = **6.104%**, exactly matching the W5
  prediction. Per-prompt W4.1-on forward counts are 96,129,96,129,129,129,129,64 and
  k5 counts are 77,123,93,110,129,128,122,64. Forward saving did not translate into
  a measurable wall saving: median +0.456%.

## 7. Gate, state, sdot, deviations

- Gate status during measurement is quoted in section 2. Post-release gate status
  after the main 32-run session: `lock: free`, `token: (none)` (log
  `w5.1_20261222_1610_gate-status-after-release.log`). No exit 74 or 75 appears in the
  main gate log; exit 0.
- Screen original recorded before wake: `screen_off_timeout=30000`,
  `stay_on_while_plugged_in=0` in `/data/local/tmp/llada/w5.1_screen_original_20261222.txt`.
  Wake set 14,400,000 / 15. After the measurement both were restored via gate with
  the W5.1 restore script. `mWakefulness` stayed Awake at the immediate post-restore
  check (the timeout was 30 s), and a later check at 16:10 also showed Awake. By 16:58
  it was Dozing; the sleep-restore gate sent KEYCODE_SLEEP as well and the post-check
  was Dozing. Final state is the original Dozing state with timeout 30000 and stay_on
  0 (logs `w5.1_20261222_1610_gate-final-check*.log` and
  `w5.1_20261222_1619_gate-sleep-restore.log`).
- sdot guard: **1,120** instructions, libggml-cpu.so SHA256
  `84a767b66d6caa46d9ea5ae892285ff3e888e2581d0a535868ae9f615da0db26`
  (`evidence/w5.1-20261222-sdot.txt`).
- Deviations / incidents (all self-reported):
  1. `192.168.55.12:5555` was unreachable at 15:40 (no USB device either). A gate-
     wrapped `adb connect` to it failed. I used the online Tailscale endpoint
     `100.108.106.81:5555` after finding it with host `tailscale status`; board serial
     324753221196 confirms the same NX741J. The first gate-wrapped connection check
     showed `token: (none)` while our lock was held because the old serial could not be
     reached before the connect. It was our own waiting gate; after release it was
     lock=free/token=(none). No `token clear` was executed. I did not use adb outside
     the gate in W5.1.
  2. During round 1, k5 math2, the probe returned rc0 and wrote its JSON, but the host
     adb daemon failed just before the JSON pull. My script did not check pull exit
     codes, so it continued; the JSON was the only missing artifact (95/96 files).
     I recovered the same original device file in a separate gate session at 16:08:14
     (remote/local SHA256 `cbb3a2e4dde0e0e57a59c1b27a038bf892486aaae9125182a3359c59b86b73ed`),
     no re-run. The 32 run rows therefore come from the original one gate session; the
     recovery gate did not measure.
  3. The preflight found the device had rebooted (uptime 15:21) and MemAvailable was
     6.3 GB. The original screen values were still 30000/0. A gate-wrapped memory
     cleanup raised free memory to 9.5 GB before the measurement gate (which then
     required --min-mem 7). The foreground YouTube playback state was PLAYING before
     and after `am kill-all`; no foreground app was stopped.
  4. The follow-up final check and sleep restore waited for another project's lock
     (project c97) without --timeout; this is the required wait policy, not a failure.
     c97 held the gate from about 16:11-16:18 and again 16:19-16:58. After our final
     release, gate status at 16:58:50 showed c97 as the new holder; this is an ordinary
     gate holder, not a token from our run. See the unique gate logs.
- No 07-production-preset.md, Box, or ggml changes were made. Because the criterion
  failed, task B (preset/Box update) was not started. The W5 quality PASS is not
  re-measured; this report closes W5.1 as a negative speed result for the pre-frozen
  criterion.
