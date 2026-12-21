# W4 Task C2: 128-token quality gate for top2 quantizations

Conditions: s32 fixed (steps160, ub160, ctx192), algorithm4 greedy, early-stop off, 8 prompts x 3 repeats per quant.

| quant | median internal ms | median wall ms | per-forward ms | tok/s internal | tok/s wall | machine natural | DSH manual natural | pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| IQ4_XS | 22366.4 | 30760.0 | 173.38 | 5.72 | 4.16 | 8/8 | 8/8 | YES |
| Q4_K_M | 26941.5 | 39725.0 | 208.85 | 4.75 | 3.22 | 8/8 | 8/8 | YES |

- Both top2 pass the W2 quality gate. IQ4_XS is faster and is the Task C best accepted candidate.
- All 48 runs rc0, n_forward=129, all3 repeat hashes identical per prompt. IQ4_XS max peak_swap_kb=0; Q4_K_M max peak_swap_kb=137472 (<1GiB).
- Timing caveat: IQ4_XS C2 completed before the second adb disconnect; Q4_K_M C2 resumed later. Speed ranking is from the same-session C1 sweep (IQ4_XS faster by 11.8% internal over Q4_K_M). In the later C2 session IQ4_XS is 17.0% faster internally than Q4_K_M, but that cross-session difference is not used for ranking.
- W4 128-token goal wall median<=25s: not reached. Best pass candidate IQ4_XS wall median is 30.760s (off early-stop).
