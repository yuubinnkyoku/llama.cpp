# Diffusion Text Generation

This directory contains implementations for Diffusion LLMs (DLLMs)

More Info:
- https://github.com/ggml-org/llama.cpp/pull/14644
- https://github.com/ggml-org/llama.cpp/pull/14771

## Parameters
The diffusion CLI supports various parameters to control the generation process:

### Core Diffusion Parameters
- `--diffusion-steps`: Number of diffusion steps (default: 256)
- `--diffusion-algorithm`: Algorithm for token selection
  - `0`: DIFFUSION_ALGORITHM_ORIGIN - Token will be generated in a purely random order from https://arxiv.org/abs/2107.03006.
  - `1`: DIFFUSION_ALGORITHM_ENTROPY_BASED - Entropy-based selection
  - `2`: DIFFUSION_ALGORITHM_MARGIN_BASED - Margin-based selection
  - `3`: DIFFUSION_ALGORITHM_RANDOM - Random selection
  - `4`: DIFFUSION_ALGORITHM_CONFIDENCE_BASED - Confidence-based selection (default)
  - More documentation here https://github.com/DreamLM/Dream
- `--diffusion-visual`: Enable live visualization during generation
- `--diffusion-greedy`: Use argmax tokens and raw-logit softmax confidence (requires `--temp 0` and `--diffusion-algorithm 4`)
- `--diffusion-early-stop`: Stop after the block that first contains the EOS token (default: off). The current block is completed first; output includes the first EOS and excludes later tokens. With no EOS in the generation window this gives the same output as the default.
- `--diffusion-step-skip high-noise|low-noise`: Experimental block transfer schedule (default: uniform). `high-noise` uses an exponent-2 cumulative token-transfer curve (more steps early); `low-noise` uses exponent 0.5 (more steps late). Default-off behavior is unchanged.
- `--diffusion-step-early-stop <k>`: Experimental greedy block convergence stop (default: off). After a step, if all still-masked positions have the same top-1 prediction for k consecutive steps, commit those predictions and end the block. The default-off path is unchanged.
- `--diffusion-prefix-cache`: Experimental LLaDA-only block-wise prefix KV cache (default: off). A block starts with one full-canvas forward; the other steps recompute only the active block and read the frozen prefix K/V. Requires block-based scheduling, non-causal attention and `shift_logits=false`.
- `--diffusion-cache-refresh <R>`: Refresh the full-canvas prefix KV cache every R steps of a block (default: 1). R=1 uses the full-canvas forward every step. Only used with `--diffusion-prefix-cache`.

### Scheduling Parameters
Choose one of the following scheduling methods:

**Timestep-based scheduling:**
- `--diffusion-eps`: Epsilon value for timestep scheduling (e.g., 0.001)

**Block-based scheduling:**
- `--diffusion-block-length`: Block size for block-based scheduling (e.g., 32)

### Sampling Parameters
- `--temp`: Temperature for sampling (higher = more random; use `--diffusion-greedy` for greedy decoding)
- `--top-k`: Top-k filtering for sampling
- `--top-p`: Top-p (nucleus) filtering for sampling
- `--seed`: Random seed for reproducibility

### Model Parameters
- `-m`: Path to the GGUF model file
- `-p`: Input prompt text
- `-ub`: Maximum sequence length (ubatch size)
- `-c`: Context size
- `-b`: Batch size

### Examples
#### Dream architecture:
```
llama-diffusion-cli -m dream7b.gguf -p "write code to train MNIST in pytorch" -ub 512 --diffusion-eps 0.001 --diffusion-algorithm 3 --diffusion-steps 256 --diffusion-visual
```

#### LLaDA architecture:
```
llama-diffusion-cli -m llada-8b.gguf -p "write code to train MNIST in pytorch" -ub 512 --diffusion-block-length 32 --diffusion-steps 256 --diffusion-visual
```

#### RND1 architecture:
```
llama-diffusion-cli -m RND1-Base-0910.gguf -p "write code to train MNIST in pytorch" -ub 512 --diffusion-algorithm 1 --diffusion-steps 256 --diffusion-visual --temp 0.5 --diffusion-eps 0.001
```
