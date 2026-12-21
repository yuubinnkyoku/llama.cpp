# W4 Task B: algorithm sweep and step-skip schedule

## B2 algorithms at s32, Q6_K, 128 tokens

| algorithm | greedy | machine natural | DSH manual natural | pass |
| ---: | --- | ---: | ---: | --- |
| 0 | off | 8/8 | 0/8 | no |
| 1 | off | 8/8 | 0/8 | no |
| 2 | off | 8/8 | 2/8 | no |
| 3 | off | 7/8 | 0/8 | no |

- alg4 baseline (W4 s32) is already 8/8 manual natural and mechanical 0. All other algorithms fail.
- B2 uses the standard non-greedy sampler path because CLI rejects --diffusion-greedy with algorithm != 4. Therefore this comparison mixes algorithm and sampler semantics; still, none reaches the W2 gate.
- Forward count was 129 for algorithms1/2/3; algorithm0 returned n_forward=123 for all8 prompts (n_output_tokens=128, early_stop_enabled=false). All rc0, max peak_swap_kb=54528 (<1GiB).

## B1 step-skip schedules (new opt-in `--diffusion-step-skip`)

| schedule | steps/block | machine natural | manual pass | note |
| --- | ---: | ---: | --- | --- |
| high_noise 16 | 16 | 8/8 | False | chat: Maybe'something / punctuation fragments |
| low_noise 16 | 16 | 5/8 | False | mechanical flags on explain1/dialogue2/knowledge1 |
| high_noise 24 | 24 | 7/8 | False | mechanical collapsed math |
| low_noise 24 | 24 | 4/8 | False | mechanical flags on explain1/dialogue2/code2/knowledge1 |

- B1 used exponent-2 cumulative transfer curve for high-noise priority and exponent 0.5 for low-noise priority. Forward counts were s16=65, s24=97 in both schedules.
- High-noise s16 had mechanical flags 0 but DSH manual not 8/8; low-noise and high-noise s24 all fail. No B1 config recovers the W2 gate.
- The new flag defaults off; the default paths are unchanged. W4 new binary SHA: see meta/w4-b1-probe-hash.txt.
