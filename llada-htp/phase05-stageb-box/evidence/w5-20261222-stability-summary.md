# W5 Task A: host Q6_K masked-prediction convergence diagnostic

Conditions: host Q6_K, 128 tokens, algorithm 4 greedy, seed 1234, steps 160, block length 32, early-stop off. Three prompts (math/chat/knowledge1) are the W3 host off runs; the other five are W5 host runs. Host is mechanism-only, not a quality gate.

Definition: for block-local steps 0..31, compare the top-1 token of every position that is still masked after this step with the value predicted for that position at the previous step. `first` is the first block-local step where all still-masked positions are unchanged vs the previous step (0-based). `longest` is the longest consecutive run of such comparisons. `first k-run` is the first step at which k consecutive comparisons are true.

## Per block
| prompt | block | first | longest | first2 | first3 | first5 | mask at first | transfer counts (sum; zeros) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| math | 0 | 20 | 2 | 21 | - | - | 13 | 32; 0 |
| math | 1 | 8 | 3 | 29 | 30 | - | 25 | 32; 0 |
| math | 2 | - | 0 | - | - | - | - | 32; 0 |
| math | 3 | 14 | 5 | 28 | 29 | 31 | 19 | 32; 0 |
| code | 0 | 13 | 14 | 19 | 20 | 22 | 20 | 32; 0 |
| code | 1 | 30 | 2 | 31 | - | - | 3 | 32; 0 |
| code | 2 | 24 | 4 | 25 | 30 | - | 9 | 32; 0 |
| code | 3 | 4 | 3 | 5 | 31 | - | 29 | 32; 0 |
| chat | 0 | 20 | 2 | 29 | - | - | 13 | 32; 0 |
| chat | 1 | 31 | 1 | - | - | - | 2 | 32; 0 |
| chat | 2 | 24 | 5 | 28 | 29 | 31 | 9 | 32; 0 |
| chat | 3 | 28 | 2 | 31 | - | - | 5 | 32; 0 |
| math2 | 0 | 12 | 2 | 31 | - | - | 21 | 32; 0 |
| math2 | 1 | 13 | 17 | 16 | 17 | 19 | 20 | 32; 0 |
| math2 | 2 | 14 | 4 | 29 | 30 | - | 19 | 32; 0 |
| math2 | 3 | 1 | 5 | 4 | 5 | 7 | 32 | 32; 0 |
| explain1 | 0 | 22 | 2 | 31 | - | - | 11 | 32; 0 |
| explain1 | 1 | 31 | 1 | - | - | - | 2 | 32; 0 |
| explain1 | 2 | 30 | 1 | - | - | - | 3 | 32; 0 |
| explain1 | 3 | 11 | 2 | 23 | - | - | 22 | 32; 0 |
| dialogue2 | 0 | 15 | 2 | 16 | - | - | 18 | 32; 0 |
| dialogue2 | 1 | 5 | 1 | - | - | - | 28 | 32; 0 |
| dialogue2 | 2 | 31 | 1 | - | - | - | 2 | 32; 0 |
| dialogue2 | 3 | 26 | 3 | 27 | 31 | - | 7 | 32; 0 |
| code2 | 0 | 3 | 3 | 28 | 29 | - | 30 | 32; 0 |
| code2 | 1 | 20 | 1 | - | - | - | 13 | 32; 0 |
| code2 | 2 | 29 | 3 | 30 | 31 | - | 4 | 32; 0 |
| code2 | 3 | 16 | 3 | 30 | 31 | - | 17 | 32; 0 |
| knowledge1 | 0 | 12 | 4 | 26 | 27 | - | 21 | 32; 0 |
| knowledge1 | 1 | 16 | 1 | - | - | - | 17 | 32; 0 |
| knowledge1 | 2 | 16 | 3 | 17 | 26 | - | 17 | 32; 0 |
| knowledge1 | 3 | 9 | 4 | 14 | 29 | - | 24 | 32; 0 |

## Criterion counts

- 32 host Q6_K blocks: first-stable <20 in **17**, first-stable >=28 in 7, no stable in 1.
- prompts with at least one block first-stable <20: **7/8** (math=2, code=2, chat=0, math2=4, explain1=1, dialogue2=2, code2=2, knowledge1=4).
- Transfer distribution: `get_num_transfer_tokens(32,32)` gives one token per step for all 32 blocks; no 0-transfer step was found. Sum of transfers per block is 32.

## Consecutive-run counts (for later k choice)

| k | blocks first k-run before20 | >=28 | no k-run |
| ---: | ---: | ---: | ---: |
| 2 | 7 | 12 | 8 |
| 3 | 2 | 11 | 16 |
| 5 | 2 | 2 | 27 |

- The Task A trigger (first single-step unchanged block <20 in most prompts) is met: 17/32 blocks and 7/8 prompts. Therefore Task B was attempted, with the caveat that consecutive k>=3 stability is much rarer than the single-step metric.
- Device IQ4_XS W4.1 off trace is not the formal host input; it is included only as a cross-check attachment. Its summary: 9/32 first<20, 7/32 >=28, 4 no stable.
