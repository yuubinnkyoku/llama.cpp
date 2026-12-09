# W1: DiT graph and rollout parity

Status: DiT and the full sampling loop match the PyTorch reference on PC.
The ViT autoencoder is not ported yet, so frames (pixels) are not compared.
The numeric gates below are provisional until the real weights are available.

## What exists

- `tools/oasis/convert_oasis.py`: safetensors -> GGUF. Two 2-D weight tensors per block
  plus patch embed, t embedder, external cond and final layer. 1-D tensors (biases, rope
  frequency tables) stay f32 in any dtype, because ggml add does not mix f32 with f16.
- `tools/oasis/oasis-dit.cpp`: DiT graph. Patch embed as four strided views, t embedder,
  external cond, 16 blocks (LayerNorm, adaLN chunk, axial spatial attention, axial
  temporal attention with an f16 causal mask, MLP with tanh GELU), final layer, and a
  host side unpatchify.
- `tools/oasis/oasis-cli.cpp`: `--dit-parity` compares one forward against reference
  dumps, `--rollout` runs the sampling loop and compares every step tensor.
- `oasis-htp/tools/dit_ref.py`: single forward reference dumps (T=2,4,8).
- `oasis-htp/tools/reference_run.py --dump-steps`: per step v and x_pred plus the noise
  streams of a short rollout (3 frames, 4 steps).

## Reference inputs

Weights are the W0 random checkpoint (seed 1234, fan-in scaled, all tensors non-zero).
The same file feeds the GGUF and the PyTorch reference, so the comparison is a graph
comparison, not a weight comparison. Real HF weights stay behind the owner gate.

## Results

Each run compares a ggml forward against a PyTorch dump of the same inputs.

| run | tensors | max rel | min cos | gate |
|---|---|---|---|---|
| DiT forward f32, T=2/4/8 | 75 | 1.75e-06 | 1.00000000 | rel 1e-4, cos 0.999999 |
| DiT forward f16, T=2/4/8 | 75 | 1.06e-03 | 0.99999972 | rel 5e-3, cos 0.99999 |
| rollout f32, 3 frames x 4 steps | 16 | 1.42e-06 | 1.00000000 | rel 1e-4, cos 0.999999 |
| rollout f16, 3 frames x 4 steps | 16 | 7.65e-04 | 0.99999981 | rel 5e-3, cos 0.99999 |

Logs: `artifacts/dit-parity-f32.txt`, `dit-parity-f16.txt`, `rollout-f32.txt`,
`rollout-f16.txt`. Extension is `.txt` because `.gitignore` has `*.log`. Every line of
those logs is a separate tensor.

The rollout run covers what a single forward cannot: the sigmoid beta schedule,
cumprod alpha, the DDIM update, dynamic noising of context frames (noise level capped at
30), the per frame noise streams (splitmix64 plus Box-Muller), and the action
conditioning over the window. All 16 step tensors agree, so the loop as a whole is
pinned, not only the block graph.

Note on the f32 numbers: the reference runs in f32 on CPU and we reproduce it in f32, so
1e-6 is rounding order, not an approximation. f16 is a storage change only and stays
inside 1e-3, with cosine above 0.9999997.

## Conventions that cost time

Most of these were real defects; they are recorded so the VAE port does not repeat them.

1. GGUF writer reverses the numpy shape into ggml ne. Do not transpose weights.
2. Patch embed token order is `h * gw + w`, so the view strides are
   `nb1 = x->nb[2] * ps` and `nb2 = x->nb[1] * ps`.
3. The graph flat order is `c + C * (h + H * w) + C * H * W * t`, not numpy C order of
   `(T, C, H, W)`. See Layout contract below.
4. ggml rope constants are ne0 fastest, so the table index is
   `r + 2 * j1 + n_embd * token`.
5. Tensors a debug mark points at are dead ends unless they are added to the graph. Mark
   writes to an extra output list and `build_dit` expands each one.
6. A strided view cannot be read with `ggml_backend_tensor_get`. Continuous copy first.
7. The reference block output includes `to_out`, and the MLP uses
   `nn.GELU(approximate="tanh")`. Both are easy to drop and each one is a visible error.

## Layout contract

The graph flat order is `c + C * (h + H * w) + C * H * W * t`: channel innermost, time
outermost. numpy C order of `(T, C, H, W)` is `t * C * H * W + c * H * W + h * W + w`,
which is a different order. Every host to graph and graph to host copy must convert.
Never assume numpy order on either side of a copy.

This is a standing rule, not a note about one bug. The parity tool converted from the
first version; the rollout did not, and that one miss produced an 8 percent error with
cosine 0.996. It did not crash and it did not look like a small numeric drift, so it
cost more time than a hard failure would have.

Expect this to come back in W3 and later. HTP offload adds more layouts: HMX tile order,
HVX register order, and the f16 pair packing in the work queue. Three conventions will
be live at once, and single forward parity cannot catch a conversion miss, because
parity runs the same converter on both sides. Any new copy path needs a round trip test
on a known pattern (a ramp or an index identity) before it carries model data.

## Gates to reuse

- f32 gate: `rel <= 1e-4`, `cos >= 0.999999`. Measured 1.75e-06, so about 60x margin.
- f16 gate: `rel <= 5e-3`, `cos >= 0.99999`. Measured 1.06e-03, so about 5x margin.
  This gate is provisional. It was measured on the W0 random checkpoint, whose weights
  are flat and fan-in scaled, not trained. W1 also says no fp16, so fp16 exists only as
  the measurement base for the HTP path. Re-measure and re-freeze both gates on the real
  HF weights before any device result is accepted against them.
- Compare per tensor, never aggregate. An aggregate hides a broken block.

## Not done

- VAE encode and decode (no pixels, no PSNR or SSIM yet).
- Action input from the vendor `.pt` on the C++ side; the rollout reads `actions.bin`.
- Real weights (owner gate) and license confirmation, both required before W2.
- Re-measure and re-freeze both numeric gates on the real weights.
- Frame level quality thresholds; they need the VAE.

## Reproduce

```
python tools/oasis/convert_oasis.py --safetensors <random-dit>.safetensors --out dit-f32.gguf --dtype f32
python oasis-htp/tools/dit_ref.py --seed 1234 --out <ref>
python oasis-htp/tools/reference_run.py --out <roll> --frames 3 --steps 4 --dump-steps
./build-host/bin/Release/llama-oasis.exe --model dit-f32.gguf --dit-parity <ref> --cases T02,T04,T08
./build-host/bin/Release/llama-oasis.exe --model dit-f32.gguf --dit-parity <roll> --rollout --frames 3 --steps 4
```

The f16 runs need the gate passed on the command line, because the default is the f32 gate
and an f16 model will show as FAIL against it:

```
./build-host/bin/Release/llama-oasis.exe --model dit-f16.gguf --dit-parity <ref> --cases T02,T04,T08 --rel 5e-3 --cos 0.99999
./build-host/bin/Release/llama-oasis.exe --model dit-f16.gguf --dit-parity <roll> --rollout --frames 3 --steps 4 --rel 5e-3 --cos 0.99999
```
