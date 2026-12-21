# W4.1: IQ4_XS adoption - early-stop on/off validation and speed

- 実施: 2026-12-22 (DSH) / 判定: Vibe
- Branch: `codex/llada-w0-arch`, base HEAD `ebbc42508` (W4)
- Scope: `llada-htp/phase04-speed/` plus the explicitly requested
  `llada-htp/phase03-termination/07-production-preset.md` update. No source code change.
- Result: **Task A prefix/EOS/forward checks all PASS. 25,000 ms target NOT reached.**

## 1. Task A: IQ4_XS x early-stop on/off

One gate session, 2026-12-22 01:43:57 to 02:04:35 JST. 8 prompts x 128 tokens x {off, on} =
16 runs. Conditions: IQ4_XS SHA256
`c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346`, `-ngl 33 -c 192 -b 160
-ub 160`, block32, steps160, algorithm4, greedy, temp0, seed1234. Off is no early-stop; on adds
`--diffusion-early-stop`. Pair order is off then on for each prompt.

- `off == W4 C2 IQ4_XS r1` token sequence: 8/8.
- `on == off` prefix through first EOS: 8/8. On outputs contain no token after EOS.
- On forward count: `((first_eos // 32) + 1) * 32` for EOS prompts (W3 definition), else 129.
  All 16 forwards matched: math 66 -> 96, chat 90 -> 96, knowledge1 57 -> 64; no-EOS 5 = 129.
- All 16 runs rc0; max peak_swap_kb = 116,992 (off) / 54,528 (on) (<1.5 GiB).
- On n_output_tokens: math 67, chat 91, knowledge1 58, the other five 128 (sum 856; off 1024).
- On n_forward / on_n_output_tokens / first_eos_position fields are in
  `evidence/w41-validation-20261222.json`; all texts are in
  `evidence/w41-texts-20261222.md`.

### All token hashes

| prompt | off hash | on hash |
| --- | --- | --- |
| math | `3bc4772c4c3dc4ab7f165d36c577e29b43796fa76661178c58e295a3143c279e` | `dbb36f69729a100d5b423803a6d5b21fb5b2ba29887f937962f42604153e2c1a` |
| code | `3400c9127ea2340781fb4e64ec95ebd712fceb473cc94b207e2bc113e3d99740` | `3400c9127ea2340781fb4e64ec95ebd712fceb473cc94b207e2bc113e3d99740` |
| chat | `1c2da055cc84029654f6d1a5d1e64fbccf21b98f6d390035016f9001919f4a98` | `9fc36896fabf3928ab3c25554d60e2531f278d5058181091a76514639dabce4c` |
| math2 | `c51fd30882d36947863c12f9026404db1f5d668996738d327ef8522752decdef` | `c51fd30882d36947863c12f9026404db1f5d668996738d327ef8522752decdef` |
| explain1 | `1dbf048f2d3ab5a5f2b85ab3e63f461a7324b40f3ded26f583b3e423c6f4257a` | `1dbf048f2d3ab5a5f2b85ab3e63f461a7324b40f3ded26f583b3e423c6f4257a` |
| dialogue2 | `3603105886ce61ce0111dc5c5346f6b06d9d3b3f9d3db0da9ff57c1e532c57d5` | `3603105886ce61ce0111dc5c5346f6b06d9d3b3f9d3db0da9ff57c1e532c57d5` |
| code2 | `f7a3d8ea362090e7d5526be5e9575a53d3f793427229acffa8a0b8c4ca1094d0` | `f7a3d8ea362090e7d5526be5e9575a53d3f793427229acffa8a0b8c4ca1094d0` |
| knowledge1 | `8058e3399fe89bf9cf6badd9a5d5401d79ba1d0b1000b18dd1bf68ced2687a76` | `68f6ac0ac10ca01bd8f380ac3d490c2cef805744bcf3306dd1554d4f9c6a940f` |

## 2. Task B: on speed and the 25 s target

Same-session paired values (n=8, each prompt is off then on):

| prompt | first EOS | off fwd | on fwd | off internal ms | on internal ms | internal save | off wall ms | on wall ms | on output tokens | on tok/s internal | on tok/s wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| math | 66 | 129 | 96 | 20,055.5 | 15,672.5 | 21.85% | 31,820 | 22,500 | 67 | 4.28 | 2.98 |
| code | -1 | 129 | 129 | 21,912.6 | 23,195.0 | -5.85% | 29,630 | 31,740 | 128 | 5.52 | 4.03 |
| chat | 90 | 129 | 96 | 23,733.6 | 17,073.3 | 28.06% | 31,830 | 26,670 | 91 | 5.33 | 3.41 |
| math2 | -1 | 129 | 129 | 25,272.1 | 24,000.1 | 5.03% | 35,020 | 36,060 | 128 | 5.33 | 3.55 |
| explain1 | -1 | 129 | 129 | 23,711.8 | 22,613.5 | 4.63% | 35,010 | 33,950 | 128 | 5.66 | 3.77 |
| dialogue2 | -1 | 129 | 129 | 24,538.3 | 24,806.8 | -1.09% | 35,080 | 37,210 | 128 | 5.16 | 3.44 |
| code2 | -1 | 129 | 129 | 23,046.8 | 23,085.1 | -0.17% | 32,970 | 36,080 | 128 | 5.54 | 3.55 |
| knowledge1 | 57 | 129 | 64 | 22,159.1 | 11,244.1 | 49.26% | 32,920 | 23,790 | 58 | 5.16 | 2.44 |

Aggregate:

| metric | off | on |
| --- | ---: | ---: |
| internal mean | 23,053.7 ms | 20,211.3 ms |
| internal median | 23,379.3 ms | 22,849.3 ms |
| wall mean | 33,035 ms | 31,000 ms |
| wall median | 32,945 ms | 32,845 ms |
| output tokens total | 1,024 | 856 |
| tok/s wall median (actual output tokens) | 3.885 | 3.494 |

- **25,000 ms target: NOT reached.** on wall median = 32,845 ms, mean = 31,000 ms. The
  same-session off wall median is 32,945 ms. Only 3 prompts reached EOS; the other 5 remain
  129 forward and dominate the median. This is reported as a negative result, not an achieved
  composition.
- EOS prompt total savings: math 4,383.0 ms (21.85%), chat 6,660.3 ms (28.06%), knowledge1
  10,915.0 ms (49.26%). W3 Q6_K reference was math 23.9% and knowledge1 25.8%. IQ4_XS has early
  EOS positions (math66, chat90, knowledge1 57; W3 Q6_K math84, chat119, knowledge1 72), so
  the comparison is not same-work: knowledge1 saves an extra block (64 vs 96 fwd), and chat
  also ends after block2 (96 vs W3 128 fwd). math 21.85% is close to W3's 23.9% reference.
- No-EOS 5 prompts have identical off/on hash and both 129 forward. Their time differences are
  noise (internal -5.85% to +5.03%; wall -9.43% to +3.03%). The large EOS savings do not move
  the median below 25 s.
- Session drift: W4.1 off wall median 32,945 ms is higher than W4 C2 IQ4_XS off 30,760 ms.
  Comparisons in this report are within the W4.1 paired session.

## 3. Gate, memory, serial and screen

- Gate start (Task A retry): `lock: HELD project=llada pid=1104 since=2026-12-22 01:43:57`,
  `token: llada pid=1104 at=2026-12-22 01:43:57`,
  `mem: MemAvailable=7 GB (7793696 kB)`; gate condition printed
  `[gate] MemAvailable=7GB >= 7GB OK`.
- Initial preflight (after 10 h idle): MemAvailable 4,565,464 kB, below the required 7 GB.
  After gated `am kill-all` cleanup: 8,112,776 kB. Before measurement: 7,793,696 kB.
  All measurement gate calls used `--min-mem 7`; no lower value was used.
- Serial at first: `gate status` mem showed unreachable. `adb devices -l` showed only USB
  board serial `324753221196`, and the required `192.168.55.12:5555` was absent. I used the
  real serial `324753221196` for preflight and the first push, then after the Broken pipe the
  `192.168.55.12:5555` device returned. The successful Task A retry used
  `NPU_ADB_SERIAL=192.168.55.12:5555` (board serial confirmed 324753221196). This transient
  serial deviation is recorded here.
- First Task A attempt (USB serial) failed during IQ4_XS push at 01:43:06 with
  `adb: failed to copy ... no response: Broken pipe` before any measurements. Gate exited 1.
  I did not stop or ask; I ran a gate-wrapped reconnect check at 01:43:37: the network serial
  was back (`adb devices -l` and `adb connect` showed 192.168.55.12:5555), then I re-ran the
  full Task A with a new dated log path. No measurement from the failed attempt was used.
- Screen: original recorded at 01:41 before wake:
  `screen_off_timeout=30000`, `stay_on_while_plugged_in=0` in
  `/data/local/tmp/llada/w4.1_screen_original_20261222.txt` (not overwritten).
  Wake set Awake and `14400000`/`15`. Before the final restore the observed settings were
  `60000`/`15` (the timeout readback differed from the value set at wake; stay_on remained 15);
  the state was `mWakefulness=Awake`. Restore set the recorded original values `30000` / `0`;
  final state was Awake. The Task A script asserted Awake at its start; no sleep event was
  observed.
- Final gate status after release:
  `lock: free`, `token: (none)`, `mem: MemAvailable=7 GB (8169976 kB)` (02:07:46).
- No `GATE_LOST`, `GATE_TIMEOUT`, or `GATE_MEM_LOW` occurred. No token clear was executed.
- W4.1 gate/result paths all include the date suffix `20261222` and a run tag; the failed first
  attempt has its own `0146_gate-taska.log`, the successful retry is
  `0144_gate-taska-retry1.log`. No dated file was overwritten.

## 4. Task C: production preset update

`llada-htp/phase03-termination/07-production-preset.md` was updated to IQ4_XS as the main
configuration: SHA256 and size, device path, c192/b160/ub160/block32/steps160/ngl33,
algorithm4 greedy seed1234, `--diffusion-early-stop`, max128, min-mem7, W4.1 expected speed
(off/on wall and internal, tok/s, forward), Q6_K as quality-focused alternative, and the
128-token-only limitation. The §0 six-clause block is unchanged.

## 5. Reproducibility and evidence

- Task A script: `scripts/32-w41-taska-earlystop-iq4xs-20261222.sh`; validator:
  `scripts/validate_w41.py`; preflight/wake: `scripts/31-w41-preflight-wake-20261222.sh`;
  final state/restore: `scripts/34-w41-final-state-restore-20261222.sh`.
- Evidence: `evidence/w41-validation-20261222.json`, `evidence/w41-texts-20261222.md`,
  `evidence/w41-summary-20261222.md`, `evidence/results-w41-20261222/` (48 files),
  `evidence/gate-w41-20261222/` (8 dated logs), `evidence/build/w41-sdot-20261222.txt`.
- sdot count is 1,120 (unchanged; lib SHA256 84a767b6...), swap threshold 1.5 GiB passed.
- Final device state: only
  `/data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf` (SHA256 c219c4...), Q4_K_M
  absent, Q6_K not present; screen restored to 30000/0. Device probe SHA256 is 207f81d4...;
  CLI remains W3 build 022c3ebb...; `run-probe-device.sh` f08f2f1b....
- No production preset was declared final here; Vibe makes the final close decision.
- W4.1 commit scope: phase04-speed additions plus the Task C-requested 07 update only.
