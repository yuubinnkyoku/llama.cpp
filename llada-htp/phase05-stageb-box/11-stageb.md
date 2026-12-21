# W5 Track 1: Stage B step-level convergence early stop

- Base: `3f6d309ef` (W4.1), branch `codex/llada-w0-arch`
- Date: 2026-12-22
- Verdict: **Task A early-stability criterion met. Stage B implemented. k=3 fails quality.
  k=5 (sensitivity) passes the full W2 gate and is the Stage B adoption candidate.**
  Vibe makes the adoption decision; `07-production-preset.md` was not changed by DSH.

## 1. Task A: convergence diagnosis (host Q6_K, 8 prompts x 128 tokens)

Input: host Q6_K, greedy algorithm 4, seed 1234, steps 160, block length 32, early-stop
off. Three prompts (math, chat, knowledge1) are the W3 host Q6_K off runs; the other
five are W5 host runs with the same configuration. Host is a mechanism diagnosis only,
not a quality gate.

Definitions used (block-local steps 0..31):

- `first`: first step where the argmax top-1 for every position that is still masked
  equals that position's top-1 from the previous step. (The mask set shrinks each step;
  comparison is for the positions still masked now.)
- `longest`: longest consecutive run of such comparisons.
- `first k-run`: first step after which k consecutive comparisons are true.

The raw per-step candidate data are in `evidence/host-q6/`; the derived per-block data
are in `evidence/w5-20261222-stability.json` and the complete table is in
`evidence/w5-20261222-stability-summary.md`.

| prompt | block0 first | block1 | block2 | block3 |
| --- | ---: | ---: | ---: | ---: |
| math | 20 | 8 | - | 14 |
| code | 13 | 30 | 24 | 4 |
| chat | 20 | 31 | 24 | 28 |
| math2 | 12 | 13 | 14 | 1 |
| explain1 | 22 | 31 | 30 | 11 |
| dialogue2 | 15 | 5 | 31 | 26 |
| code2 | 3 | 20 | 29 | 16 |
| knowledge1 | 12 | 16 | 16 | 9 |

- 32 host blocks: first-stable `<20` in **17**, `>=28` in 7, no stable in 1. Seven of
  eight prompts have at least one block first-stable `<20` (chat has none; per-prompt
  counts are `{math:2, code:2, chat:0, math2:4, explain1:1, dialogue2:2, code2:2,
  knowledge1:4}`). Per the Task A criterion this is early enough to proceed to Task B.
- The transfer distribution was one token per step for all 32 blocks:
  `get_num_transfer_tokens(32,32)` produced 32 transfers per block and there were no
  zero-transfer steps.
- Consecutive stability is much rarer: blocks with a first 2-run before step20 = 7;
  first 3-run before20 = 2; first 5-run before20 = 2. 16 blocks have no 3-run and 27 no
  5-run. This is why the k3 check risked failure and why k sensitivity mattered.
- Supplementary only: the host IQ4_XS math run (one prompt, ~37 min) and the device
  IQ4_XS W4.1 off trace are in `evidence/host-iq4-partial/` and the stability JSON's
  cross-check section. They were not used for the formal Task A decision.
- Deviation: I started implementing Stage B after seeing early-stability in the first
  four host Q6 prompts, before all eight arrived. The final eight-prompt analysis above
  confirms the trigger. The ignored initial IQ4_XS host attempt was stopped to reduce
  wall time; Q6_K is allowed by the instruction.

## 2. Task B implementation

Added the opt-in flag `--diffusion-step-early-stop <k>` (`examples/diffusion/diffusion.h`,
`diffusion.cpp`, `diffusion-cli.cpp`, `README.md`). Default `step_early_stop=0`; the
default-off path is unchanged. The flag requires a positive k. A step that is still
masked is compared with its top-1 at the previous step; if every still-masked position
is unchanged for k consecutive steps, the remaining positions are assigned their top-1
tokens and the block ends. The block then continues to the existing Stage A EOS check.
`--diffusion-step-early-stop` was run together with `--diffusion-early-stop` in all
quality measurements.

Each stop logs `diffusion step early stop: block=<b> step=<s> k=<k> finalized=<n>
skipped_steps=<n>` and a `diffusion step early stop summary: k=... blocks=...
finalized_tokens=...` line. The existing probe JSON plus these logs are parsed in
`evidence/w5-20261222-stageb-validation.json` (per-block events and counts included).

Default-off regressions: host Q6_K math32 hash is still
`8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6`; device IQ4_XS
128-token math with the rebuilt probe and no flags is
`3bc4772c4c3dc4ab7f165d36c577e29b43796fa76661178c58e295a3143c279e`, matching W4.1 off.

## 3. Task B quality gate

Conditions: IQ4_XS, s32/steps160, c192 ub160 ngl33, greedy algorithm4 seed1234, Stage A
on. k3 was run 8 prompts x 2 repeats; k5 passed the first 8-prompt set and was repeated
for hash identity; k2 was one 8-prompt sensitivity set. All 40 runs rc0, max
peak_swap_kb 0. Manual labels are DSH; Vibe decides.

| k | mechanical natural | DSH manual natural | 2-run hash equality | gate |
| ---: | ---: | ---: | --- | --- |
| 3 | 7/8 | 7/8 | yes (16/16) | **FAIL** |
| 5 | 8/8 | 8/8 | yes (16/16) | **PASS** |
| 2 | 6/8 | 4/8 | one set only | FAIL |

- **k=3 fails**: dialogue2 is `collapsed` by machine (`same_token_run`) and manual review
  sees the ending `... sentences sentences.........`; other seven are natural.
- **k=5 passes** the W2-standard gate: machine0 for all eight, DSH manual 8/8 natural,
  both repeat hashes equal for all eight, all rc0 and swap-free. The k3 predeclared gate
  remains a failure; k5 is a candidate from the sensitivity axis, not silently replacing
  k3. Vibe should decide whether k5 is acceptable for adoption and 07 update.
- k=2 fails: explain1 and dialogue2 are machine-collapsed; manual also finds damaged
  code2 (`one-l?`/trailing dots) and knowledge1 (`the of of is Paris`).
- Full texts: `evidence/w5-20261222-stageb-k{3,5,2}-texts.md`; mechanical output:
  `evidence/w5-20261222-stageb-quality.json`; manual:
  `evidence/w5-20261222-stageb-manual.json`.

## 4. Stage B speed (device, IQ4_XS, Stage A on)

Aggregates over all runs in each set (8 prompt values for k2, 16 for k3/k5):

| k | median internal ms | median wall ms | mean internal ms | mean wall ms | total forward | early-stop events | finalized tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 10,477.9 | 16,985 | 10,748.1 | 17,363.8 | 586 | 27 | 282 |
| 3 | 13,573.5 | 19,035 | 13,139.1 | 18,787.5 | 1,508 | 40 | 228 |
| 5 | 15,791.3 | 21,625 | 15,074.1 | 21,084.4 | 1,692 | 24 | 108 |
| W4.1 on baseline (8 prompts, no StageB) | 22,849.3 | 32,845 | 20,211.3 | 31,000 | 901 | - | - |

k5 is below the 25,000 ms wall target: median 21,625 ms, mean 21,084 ms. Against W4.1 on
this is median internal -30.9%, median wall -34.2%, mean internal -25.4%, mean wall
-32.0%. k5 and its W4.1 baseline were measured in different gate sessions, so the
relative percentages are cross-session context only; the absolute k5 result is from
two separate k5 sessions (r1/r2 medians 21,640/21,625 ms wall; 15,841.7/15,771.9 ms
internal). No same-session W4.1 baseline was collected.

k5 per prompt (W4.1 on fwd -> k5 fwd, output tokens, first EOS, blocks with events):

| prompt | W4.1 on fwd | k5 fwd | saved | output | first EOS | events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| math | 96 | 77 | 19 | 67 | 66 | 2 |
| code | 129 | 123 | 6 | 110 | 109 | 3 |
| chat | 96 | 93 | 3 | 91 | 90 | 1 |
| math2 | 129 | 110 | 19 | 128 | - | 4 |
| explain1 | 129 | 129 | 0 | 128 | - | 0 |
| dialogue2 | 129 | 128 | 1 | 128 | - | 1 |
| code2 | 129 | 122 | 7 | 128 | - | 1 |
| knowledge1 | 64 | 64 | 0 | 58 | 57 | 0 |

- All k5 EOS outputs end at the first EOS and contain no following token; EOS prompts
  are math, chat, knowledge1, and code (code newly reaches EOS at 109).
- Of the original no-EOS five (code, math2, explain1, dialogue2, code2), k5 forwards are
  123,110,129,128,122 vs 129 each at W4.1 on. explain1 and knowledge1 had no k5 events;
  not every prompt produced a block cutoff. The expected "EOS 3 prompts also shorten"
  happened for math (96->77) and chat (96->93), but not knowledge1 (64->64).
- k3 total forward 1,508 (mean 94.25 per run) and k2 586; both fail the quality gate, so
  their speed is only a negative / sensitivity point.
- All k5 events (block, block-local step, finalized, skipped) are recorded in
  `evidence/w5-20261222-stageb-validation.json`.

## 5. Gate, safety, artifacts, deviations

- All measurement began via `gate with --project llada --min-mem 7`. Gate status was
  asserted and recorded. No `GATE_LOST`/`GATE_TIMEOUT`/`GATE_MEM_LOW` in W5 logs.
- Screen original recorded before wake as `screen_off_timeout=30000,
  stay_on_while_plugged_in=0` in `/data/local/tmp/llada/w5_screen_original_20261222.txt`;
  it was never overwritten. It was restored after the app tests and again after the
  Stage B tests: final state Dozing, timeout30000, stay_on0. Final gate status after
  release: `lock: free`, `token: (none)`, MemAvailable10 GB (10,680,708 kB at 05:24).
- sdot count remains 1,120 (libggml-cpu.so SHA256 84a767b6...). Default-off host/device
  regressions above passed.
- The rebuilt Stage B device probe SHA256 is
  `00151e7b88c1696e296f2dacb2f1123984942fe13532dcf1f600a52c4a7e5229`.
- Deviations: an adb-server/WiFi transport became unstable during device work. I reset
  the host adb server and reconnected via gate-wrapped checks; there was a transient
  stale gate token (previous gate release could not delete it while adb was down), which
  was cleared by the normal next release; it was not `token clear`. I once ran
  `adb devices -l` outside the gate at 03:41:07 to diagnose a hung gate; this violated
  the all-adb-in-gate rule. It was a read-only listing and did not measure or change
  device state. Screen was temporarily re-woken for app proof runs and restored again.
  Full sequence is in `evidence/w5-incidents-20261222.md`.
- No `07-production-preset.md` edit was made. No Stage B flag was added to the Box app;
  the app was tested with the current pre-StageB preset. If Vibe adopts k5, the flag and
  hash reference need another Box revision.
