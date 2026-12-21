# W4 Task A: Q6_K steps/block sweep summary

3 gate runs per prompt x 8 prompts per point, all in one gate session (2026-12-20 23:13 - 2026-12-21 00:34). early-stop off, Q6_K, 128 tokens.

| steps/block | n_forward (expect) | median internal ms (24) | median wall ms (24) | per-forward ms | tok/s internal | tok/s wall | manual natural | machine natural | PASS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 32 | 129 | 34183.0 | 51565.0 | 264.98 | 3.74 | 2.48 | 8/8 | 8/8 | YES |
| 24 | 97 | 25516.4 | 42305.0 | 262.57 | 5.02 | 3.03 | 6/8 | 8/8 | no |
| 16 | 65 | 17164.1 | 34050.0 | 263.96 | 7.46 | 3.76 | 5/8 | 7/8 | no |
| 12 | 49 | 13006.2 | 29905.0 | 265.43 | 9.84 | 4.28 | 2/8 | 8/8 | no |
| 8 | 33 | 8882.3 | 26785.0 | 269.16 | 14.41 | 4.78 | 1/8 | 4/8 | no |

- All three repeats have identical output token hashes; all rc=0; all n_forward equal expected; max peak_swap_kb=54784 (<1GiB).
- Manual failures (DSH):
  - s24: code=damaged (basic basic); code2=damaged (theing / s[::-::-1])
  - s16: chat=collapsed (let let ... loop); dialogue2=damaged (LetFirst,: / donick); code2=damaged (that ways / both's)
  - s12: math=damaged (malformed think> marker); code=damaged (I use and b); chat=collapsed (quote/punctuation repetition); explain1=damaged (the it's / eyes reflects); dialogue2=damaged (LetFirst / punctuation); code2=collapsed (Theing / repeated fragments)
  - s8: code=collapsed (collapsed repetition); chat=collapsed (quote repetition loop); math2=damaged (First, 3 break 37...); explain1=damaged (garbled words / fragments); dialogue2=collapsed (repeated words / fragments); code2=collapsed (liner repetition loop); knowledge1=damaged (I, I Paris / malformed closing)
- s32 is exactly W2 q6_s32 output (hash match all8); pass.
