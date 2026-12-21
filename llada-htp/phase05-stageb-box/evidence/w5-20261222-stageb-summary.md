# W5 Task B: Stage B step-early-stop results (IQ4_XS s32, Stage A on)

Conditions: IQ4_XS, steps160, block32, c192, ub160, ggl33, algorithm4 greedy, seed1234, Stage A on. Runs in one device test sequence; k3 16 runs (2 repeats), k5 16 runs (2 repeats), k2 8 runs (1 set). All rc0, max peak_swap 0, 128 outputs for no-EOS prompts.

## Summary

| k | mechanical natural | manual natural | quality gate | repeats (hash equal) | median internal ms (all runs) | median wall ms (all runs) | mean internal ms | mean wall ms | total forward (all runs) | events | finalized tokens |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 6/8 | 4/8 | FAIL | 1 (True) | 10477.9 | 16985 | 10748.1 | 17363.8 | 586 | 27 | 282 |
| 3 | 7/8 | 7/8 | FAIL | 2 (True) | 13573.5 | 19035 | 13139.1 | 18787.5 | 1508 | 40 | 228 |
| 5 | 8/8 | 8/8 | PASS | 2 (True) | 15791.3 | 21625 | 15074.1 | 21084.4 | 1692 | 24 | 108 |
- W4.1 on baseline for comparison: median internal 22,849.3 ms, median wall 32,845.0 ms, mean 20,211.3/31,000 ms, total forward 901 for 8 prompts (1,802 for 2 repeats).
- **k=3 (predeclared gate) FAILS** because dialogue2 ends in a collapsed "sentences sentences ..." repetition (machine flagged `same_token_run`).
- **k=5 (sensitivity) PASSES** 8/8 machine0 and 8/8 DSH manual natural, with two-run token hash identity. It is the Stage B adoption candidate. It is below the 25,000 ms wall target: median 21,625 ms (all 16 runs), mean 21,084 ms. Vibe makes the adoption decision.

## k=5 per prompt

| prompt | W4.1 on fwd | k5 fwd | saved | outputs | first EOS | event blocks | events detail (block,step,finalized,skipped) | total ms | wall ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| math | 96 | 77 | 19 | 67 | 66 | 2 | b1@29 f2 s2; b2@14 f17 s17 | 9941.2 | 15470 |
| code | 129 | 123 | 6 | 110 | 109 | 3 | b0@28 f3 s3; b1@30 f1 s1; b2@30 f1 s1 | 16470.1 | 22660 |
| chat | 96 | 93 | 3 | 91 | 90 | 1 | b0@28 f3 s3 | 12612.5 | 18550 |
| math2 | 129 | 110 | 19 | 128 | - | 4 | b0@28 f3 s3; b1@18 f13 s13; b2@29 f2 s2; b3@30 f1 s1 | 15213.3 | 20620 |
| explain1 | 129 | 129 | 0 | 128 | - | 0 | - | 19766.7 | 25620 |
| dialogue2 | 129 | 128 | 1 | 128 | - | 1 | b3@30 f1 s1 | 19697.0 | 25740 |
| code2 | 129 | 122 | 7 | 128 | - | 1 | b0@24 f7 s7 | 17870.3 | 24710 |
| knowledge1 | 64 | 64 | 0 | 58 | 57 | 0 | - | 9335.9 | 15370 |

- k5 EOS prompts: math (66), chat (90), knowledge1 (57), plus code newly reaches EOS at109. Outputs end at first EOS; no token after EOS.
- No-EOS prompts at the original W4.1 set (code, math2, explain1, dialogue2, code2) fwd: baseline 129 each -> k5 123,110,129,128,122. Code also newly reaches EOS. explain1 and knowledge1 have no k5 early-stop events; not every prompt had a block cutoff (12 events on 6 prompts).
- The k3 gate was the declared condition and failed. k5 was a sensitivity run; after its first set passed quality, a second set was run to confirm hash identity. No 07-preset update is made here.
