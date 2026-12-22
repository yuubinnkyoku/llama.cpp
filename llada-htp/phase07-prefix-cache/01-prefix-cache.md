# W7 prefix KV cache: BLOCKED at the Task A precondition

- Date: 2026-12-22
- Base: `c277d08d7` (W6 report), branch `codex/llada-w0-arch`.
- Status: **implementation stopped before adding any W7 flag**.
  The current LLaDA graph does not use the llama KV cache at all, so the requested
  prefix KV cache cannot be implemented only under `examples/diffusion/`. This is
  the `src/` / graph change case covered by W7 section 2.4: stop and report to
  Vibe for an instruction.
- No W7 source change, no host parity run, no quality run and no device measurement
  were made. This additions-only report and its evidence are the only W7 files.

## 1. Task A precondition answer

**The premise "every step recomputes the full canvas" is correct.** In
`examples/diffusion/diffusion.cpp` 263-277, every step clears the batch and adds
one entry for every index `0 .. params.max_length`:

```cpp
for (int32_t step = 0; step < steps_per_block; step++) {
    ...
    batch.clear();
    for (int32_t i = 0; i < params.max_length; i++) {
        batch.add(output_tokens[i], i, 0, true);
    }
```

`diffusion-cli.cpp` 260-263 sets `diff_max_length = params.n_ubatch`; W7's fixed
configuration is `-ub160`, so this is **160 tokens on every `llama_process` call**
(active block + committed blocks + prompt + every future masked block), not a
32-token block batch. `n_forward` in the existing probe JSON is the number of
these full-canvas calls (it is the step-callback count).

So the 32-row active / 160-row refresh premise is correct as an upper-level
description of the work. However, the existing LLaDA graph gets these 160 rows
without a KV cache.

## 2. The actual blocker: `src/models/llada.cpp` is explicitly no-cache

- `src/models/llada.cpp` 89-116:
  - line 90: `auto * inp_attn = build_attn_inp_no_cache();`
  - line 114: `build_attn(inp_attn, ... Qcur, Kcur, Vcur ...)` (the no-cache overload).
  - There is no `build_attn_inp_kv()` / `build_input_k_idxs()` / KV read-or-write
    path anywhere in this graph.
- `src/llama-graph.cpp` 3386-3406 (`build_attn_inp_no_cache`):
  - the comment says `there is no KV cache, so the KV values are the tokens of
    the batch`;
  - `n_kv = GGML_PAD(n_tokens, 256)` and `self_attn_mask` is built for the current
    batch only.
- `src/llama-graph.cpp` 3431-3454 (no-cache `build_attn`): it pads `k_cur` and
  `v_cur` from the **current batch** to the mask width and calls
  `build_attn_mha(q, k, v, ...)` directly. It never reads or writes a persistent
  K/V tensor.
- `src/llama-context.cpp` 1745-1751: `llama_set_causal_attn(false)` only sets a
  boolean in `cparams`; it does not select a cache-attention graph. There is no
  public `llama_context_params` / CLI option of the diffusion example that swaps
  LLaDA to a KV-cache graph.
- `examples/diffusion/diffusion-cli.cpp` does pass `ctx_params.type_k`/`type_v`,
  but the LLaDA graph was compiled to use `build_attn_inp_no_cache()` and does not
  reference that cache. No cache-related branch exists in
  `examples/diffusion/diffusion.{h,cpp}`.

Consequences for the requested implementation:

1. If `llama_process` is given only the **active 32 tokens**, the no-cache graph
   computes attention only over those 32 tokens. The prompt and committed prefix
   are not available to attention at all, so the result is not the requested
   approximation and is not a candidate for the R=1 parity anchor.
2. If it is given **all 160 tokens every step**, that is the current baseline.
   There is no per-layer persistent K/V buffer in the graph to freeze or read.
3. Carrying K/V across steps requires changing the LLaDA graph (at least
   `src/models/llada.cpp`, using `build_attn_inp_kv`/the KV `build_attn` overload),
   likely adding a context/graph selection path in `src/llama-graph.*` and
   `include/llama.h`, and then orchestrating prefix/active positions from
   `examples/diffusion`. That is outside the only-allowed
   `examples/diffusion/` scope. Duplicating the model graph from examples would
   still require core-internal graph/model structures and is not a legitimate
   examples-only solution.

The complete source trace with line excerpts is
`evidence/w7-20261222-precondition.md`; the structured facts are in
`evidence/w7-20261222-precondition-facts.json`.

## 3. What a cache-capable LLaDA graph would need to settle next

This is a design note for Vibe's decision, not an implemented design:

- Add a KV-attention path for `LLM_ARCH_LLADA`: use `build_attn_inp_kv()` and the
  corresponding `build_attn` overload with `Qcur`, `Kcur`, `Vcur`, while keeping
  the non-causal mask. This is a `src/models/llada.cpp` change and likely needs a
  context option/API to select it; the default no-cache path must remain
  bit-for-bit unchanged.
- Define the frozen prefix precisely. The baseline sees all 160 positions. To keep
  its attention neighborhood at R=1 and at block refresh, a faithful frozen
  "prefix" must include the **future masked blocks** as well as the prompt and
  committed blocks, and exclude only the active 32 positions. The W7 wording
  `prompt + committed + active block` omits the future masks; changing the
  canvas to that shorter set would change outputs even before adding a cache. I
  would need Vibe's confirmation of this scope/definition. A refresh would then
  be one full 160-position forward; an active forward would be 32 positions using
  the frozen K/V for all 128 other positions and refreshing the active block's
  K/V on each step. The no-cache graph, not the batch size, is the immediate
  blocker.
- With a cache graph, R=1 means a refresh before every step (same token set as
  today), and R=32 means one refresh per 32-step block plus active forwards for
  the remaining steps. Forward-type counts/times would need to be logged from the
  example because the current probe JSON only has the existing `n_forward` /
  total `total time` fields.
- The expected 166ms -> 40-60ms / 30s -> 15-17s gain cannot be assessed until a
  cache-capable graph exists. The current code gives no such path to measure.

## 4. Gate, sdot, and state

- No W7 device operation was performed; no gate was acquired, no screen value
  changed, and no measurement or gate status "during run" exists. The read-only
  gate status snapshot at 20:40:50 was:
  `lock: free`, `token: (none)`, `mem: MemAvailable=6 GB (6514584 kB)`.
  This is attached as `evidence/w7-20261222-gate-status-no-run.log`; no
  `--min-mem 7` measurement could be attempted because there was no measurement
  to gate. No token clear was run.
- sdot remains **1,120** (same libggml-cpu.so SHA256
  `84a767b66d6caa46d9ea5ae892285ff3e888e2581d0a535868ae9f615da0db26`);
  file `evidence/w7-20261222-sdot.txt`.
- Working tree at this point has no W7 source edits; only this report/evidence are
  added (and committed together, as in earlier report commits).
- No W7 deviations occurred beyond the blocked precondition report itself. The
  earlier W6 state and branch are unchanged; Box was not touched.
