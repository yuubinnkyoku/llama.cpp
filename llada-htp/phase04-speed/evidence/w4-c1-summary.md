# W4 Task C1 quantization speed sweep (math, 64 tokens, s32)

Conditions: Q6_K steps/block 32 fixed best (Task A), max new64, `-c128 -b96 -ub96 --diffusion-steps 96`, algorithm4 greedy, early-stop off, 3 runs each, one gate session.

| quant | bytes | sha256 | median internal ms | median wall ms | per-forward ms | tok/s internal | tok/s wall |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Q5_K_M | 5460557312 | `88836c8ac3019d50553d0b4e27acb1402368582ca3a233260e49888045139255` | 10059.7 | 18560.0 | 154.76 | 6.36 | 3.45 |
| Q4_K_M | 4713971200 | `65bb22ea09efcc2c34a4e228e5edb923aa8771b5c3769f4b545be6aa7636d12b` | 9176.8 | 15440.0 | 141.18 | 6.97 | 4.15 |
| IQ4_XS | 4294016512 | `c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346` | 8093.7 | 13400.0 | 124.52 | 7.91 | 4.78 |

- Speed rank: IQ4_XS > Q4_K_M > Q5_K_M. Top2 for C2: IQ4_XS and Q4_K_M.
- All 9 runs rc0, n_forward=65, all three repeats of each q had one identical output hash. Max peak_swap_kb=54528 (<1GiB).
