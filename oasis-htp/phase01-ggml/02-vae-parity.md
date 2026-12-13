# W1: VAE graph and pixel parity

Status: the ViT autoencoder matches the PyTorch reference on PC, and the DiT rollout now ends
in frames. Nothing in this report ran on the device.

## What exists

- `tools/oasis/convert_oasis.py`, VAE branch: 228 tensors, names prefixed `vae.`. The patch
  embed keeps the conv weight order `oc, ic, kh, kw`, which is the order `ggml_im2col` writes,
  and stays f32 in both dtypes. Derived state (the 18 non-persistent `rotary_freqs` buffers)
  is not written; the loader recomputes it.
- `tools/oasis/oasis-vae.cpp`: encode and decode graphs. Patch embed is `ggml_im2col` plus one
  matmul, encoder 6 blocks, decoder 12, attention through `ggml_flash_attn_ext` with the axial
  pixel rotary built on the host, and `ggml_gelu_erf` in the MLP. The VAE uses the exact GELU;
  the DiT uses the tanh variant.
- `tools/oasis/oasis-model.cpp`: `oasis_vae_load`, the VAE hparams, and the rope table.
- `tools/oasis/oasis-cli.cpp`: `--vae`, `--vae-parity`, `--vae-encode`, `--vae-decode`,
  `--frame-dir`, `--frame-ref`, `--smoke`, `--layout-selftest`.
- `oasis-htp/tools/vae_ref.py`: reference dumps. The manifest records shapes and hashes.
- `oasis-htp/tools/vae_pixels.py`: PSNR and SSIM over frame dumps.

## Reference inputs

Weights are `random-vae.safetensors`, the same W0 random checkpoint the reference harness
writes. Prompt is `roll1/prompt.bin`; the encode input is `prompt * 2 - 1`. The decode input is
`latent_f00 / 0.07843137255`, which is the exact tensor the vendor loop passes to `vae.decode`.

## Results

All runs are f32 on CPU. Every row is a separate tensor; nothing is aggregated.

| run | tensors | worst rel | min cos | gate |
|---|---|---|---|---|
| VAE encode, image to mean | 10 | 2.79e-06 | 1.00000000 | rel 1e-4, cos 0.999999 |
| VAE decode, latent to image | 16 | 7.61e-07 | 1.00000000 | same |
| rollout to frames, f00..f02 | 3 | 4.4e-06 abs | n/a | see the frame gate |

Logs: `artifacts/vae-parity-f32.txt`, `rollout-frames-f32.txt`, `vae-pixels-f32.txt`.

Encode covers `patch_embed`, `encoder.0` to `encoder.5`, `enc_norm`, `moments` and `mean`.
Decode covers `post_quant`, `decoder.0` to `decoder.11`, `dec_norm`, `predictor` and the
unpatchified image. The unpatchified image is compared in numpy order, so the host copy is
part of the test.

### Derived state

The reference holds 18 non-persistent `rotary_freqs` buffers, one per block, all bit identical.
The port writes none of them and rebuilds the table at load from the hparams: positions
`linspace(-1, 1)` per axis, base frequencies `linspace(1, max_freq / 2, head_dim / 16) * pi`,
both axes concatenated, and an identity entry for the half of the head that does not turn.

The check compares the rebuilt table with the reference buffer: worst deviation 3.05e-05 in
cos and sin, which is one float32 ulp of the largest angle (288 pi), and 0 of 18432 pairs
outside a 1e-6 relative angle tolerance. `artifacts/vae-parity-f32.txt` line 2.

### End to end encode

`mean * 0.07843137255`, reshaped the way `reference_run.py` does, matches
`roll1/latent_f00.bin` with max abs 2.53e-07 and rms 5.38e-08 on a latent whose largest
magnitude is 0.247. This is the same latent the vendor loop starts from.

### Pixels

| frame | max abs | rms | PSNR | SSIM |
|---|---|---|---|---|
| f00 | 1.61e-06 | 2.12e-07 | 133.47 | 1.0000000 |
| f01 | 4.38e-06 | 4.66e-07 | 126.64 | 1.0000000 |
| f02 | 4.14e-06 | 4.59e-07 | 126.77 | 1.0000000 |

Reference frames are `refH/frame_f00..f02.bin` from the W0 runs, which are byte identical to a
fresh reference decode of the same latents.

### Two run self consistency

Two runs of `--vae-parity` produce the same log, character for character. Two runs of the
rollout and frame decode produce the same three frame files, byte for byte. The two were also
bit identical across a rebuild, so the thread count does not move the result.

## Gate proposal, to freeze after review

- Tensor gate, f32: `rel <= 1e-4` and `cos >= 0.999999`, per tensor. Same as the DiT, measured
  margin is about 36x.
- Frame gate, f32: per frame `PSNR >= 60 dB` and `SSIM >= 0.9999`. Measured worst is 126.64 dB
  and SSIM 1.0000000. The frame gate is not redundant: while the frame path was missing the
  division by the scaling factor it produced 20.1 dB and 11.7 dB, and the latent comparison was
  already clean, so only the pixel gate catches that class of error.
- Both gates were measured on random weights. Re-frozen on the real checkpoint in W2b; the
  values and the reasoning are in `phase02-device/01-cpu-rollout.md`, `### Gate re-freeze on
  real weights`: f32 `rel 3e-4` and `cos 0.999999`, f16 `rel 2e-2`, `rms 5e-3` and
  `cos 0.9999`, frame gate unchanged at `PSNR 60 dB` and `SSIM 0.9999`.

## Defects found

1. qkv token stride. The q, k and v views used `n_embd * 4` as the token stride, but the packed
   qkv row is `3 * n_embd`. From block 0 on, rel was about 1.0 with cosine 0.5.
2. Flash attention result order. `ggml_flash_attn_ext` creates its result as
   `permute(0, 2, 1, 3)` of q, so it is already `[head_dim, heads, tokens]`. The extra permute
   plus cont was wrong and cost about 0.3 rel.
3. A view has no buffer. `mean` is a slice of `moments`, and `ggml_backend_tensor_get` on a view
   with no buffer segfaults. Fixed with `ggml_cont`, and `oasis_tensor_get` now refuses a view
   instead of crashing.
4. Frame path scaling. The rollout holds scaled latents and the reference divides by the scaling
   factor before decode. Passing the scaled latent gave 20.1 dB on frame 0 and 11.7 dB later.
5. im2col layout. `ggml_im2col` wants the image as `[width, height, channels, batch]`, so the
   encode graph needs one explicit permute and contiguous copy of the channel innermost input.
6. Rope table rounding. torch builds its positions with a float32 linspace that differs from the
   exact value by about one ulp. At 288 pi that moves cos by 3e-5. Harmless, but it is why the
   table check uses a relative angle tolerance instead of a fixed one.
7. One thread. ggml-cpu starts with one thread, so the PC run was about 5x slower than the
   machine allows. `OASIS_THREADS` sets the count; the default is the machine, capped at 16.
   The DiT f32 parity log still reproduces byte for byte with threads on.

## Smoke test

Random weights, `--smoke`, which runs the whole loop and only looks for non finite values.

| run | forwards | mean forward | worst forward | result |
|---|---|---|---|---|
| 100 steps x 4 frames | 300 | 4.3 s | 13.3 s | PASS, 0 failing, 24 min |
| 32 frames x 1 step | 31 | 22.7 s | 60.0 s | PASS, 0 failing, 13 min |

The per window cost grows from 2.3 s at window 2 to 40.9 s at window 32. The two worst values
are single outliers on a shared machine, not the trend; the mean above is the number to use.

Logs: `artifacts/smoke-100x4.txt`, `smoke-32x1.txt`. Both runs also decoded every frame
afterwards, 4 and 32 images, all finite and inside [0, 1] after the clamp. The psnr column in
those logs is 0 because the run passes no reference frames.

The literal 100 step x 32 frame run does not fit this machine. Over the 31 window lengths the
mean forward is 22.7 s, so 31 x 100 forwards is about 19.5 hours. The two runs above cover the
full 100 step schedule and the largest window separately. The per forward timing is printed by
the smoke path, so the projection comes from measurement.


## Not done

- VAE f16. Skipped on purpose, W1 says f32. The converter already writes it for the HTP
  measurement base, but no parity run was made.
- Real weights and the license check, both owner actions, still required before W2.
- Frame quality thresholds for a trained checkpoint; the random decoder output is noise, so the
  SSIM above says the port is faithful, not that the model is good.

## Reproduce

```
python tools/oasis/convert_oasis.py --safetensors <random-vae>.safetensors --out oasis-vae-f32.gguf --dtype f32
python oasis-htp/tools/vae_ref.py --weights <random-vae>.safetensors --prompt <roll>/prompt.bin --latents <roll> --out vaeref
./build-host/bin/Release/llama-oasis.exe --vae oasis-vae-f32.gguf --vae-parity vaeref
./build-host/bin/Release/llama-oasis.exe --vae oasis-vae-f32.gguf --vae-encode vaeref/encode/in/x.bin --vae-out our-mean.bin
./build-host/bin/Release/llama-oasis.exe --model oasis-dit-f32.gguf --dit-parity <roll> --rollout --frames 3 --steps 4 --vae oasis-vae-f32.gguf --frame-dir frames --frame-ref <ref frames>
python oasis-htp/tools/vae_pixels.py --ref <ref frames> --our frames
./build-host/bin/Release/llama-oasis.exe --model oasis-dit-f32.gguf --dit-parity x --rollout --frames 4 --steps 100 --smoke --vae oasis-vae-f32.gguf --frame-dir smoke-frames
```
