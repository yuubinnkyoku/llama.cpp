# W7 revision-1 design note and planned diff surface

Date: 2026-12-22. Base for the implementation: `0a7d41124` (W7 precondition
report). Revision 1 authorizes the LLaDA-only KV attention path.

## Precondition and scope

- The earlier check stands: every baseline step submits all `params.max_length`
  = 160 positions to `llama_process`. `n_forward` is the count of those calls.
- `src/models/llada.cpp` used `build_attn_inp_no_cache()` only. This revision
  adds an opt-in path using `build_attn_inp_kv()` and the KV overload of
  `build_attn`; the no-cache call is still the default branch.
- `llama_model::create_memory` still returns nullptr for LLaDA. The
  context constructor therefore conditionally constructs a plain
  `llama_kv_cache` only when the new `llama_context_params` opt-in is true.
  `src/llama-model.cpp` is not touched.
- Scope stays to the approval: `src/models/llada.cpp`,
  `src/llama-graph.*` (none needed at the end), `src/llama-context.*`,
  `include/llama.h`, and `examples/diffusion/`. No ggml/hexagon/conversion/
  probe/Box changes.

## Planned files and expected size (before editing)

| file | planned change |
| --- | ---: |
| `include/llama.h` | +1 field: `llama_context_params.diffusion_prefix_cache`, default false |
| `src/llama-cparams.h` | +1 internal bool |
| `src/llama-context.cpp` | ~20 lines: assign flag, validate LLaDA/non-causal/n_seq_max=1, construct KV memory when the flag is on; default initializer false |
| `src/models/llada.cpp` | ~20 lines: branch to `build_attn_inp_kv`/KV `build_attn`, leave no-cache branch intact |
| `src/llama-batch.h`, `src/llama-batch.cpp` | 1 bool plus a guard, added after host smoke exposed the append-only position invariant (see below) |
| `examples/diffusion/diffusion.h` | +2 params fields: prefix_cache, prefix_cache_refresh |
| `examples/diffusion/diffusion.cpp` | ~80 lines: refresh/active batching, active-range removal, per-type stats, validation |
| `examples/diffusion/diffusion-cli.cpp` | ~26 lines: parse `--diffusion-prefix-cache`, `--diffusion-cache-refresh R`, forward the context flag |
| `examples/diffusion/README.md` | 2 lines of flag documentation |

The first host full-window R=32 smoke showed that the ordinary batch allocator
requires new positions to be exactly `max_position + 1`. For a non-final block,
that check rejects adding the active 32 positions back after their KV cells were
removed (the 128 frozen cells, including future masks, remain). The minimal
LLaDA-only opt-in is a `llama_batch_allocr.allow_reused_positions` bool with one
guard in the single-position path; `llama_context` sets it only for this context
flag. This adds `src/llama-batch.h` and `src/llama-batch.cpp` to the initial plan.
It is not a backend change and the default path is unchanged.

The `src/llama-graph.*` edits are not needed because the existing KV input and
KV `build_attn` overload already take arbitrary Q/K/V and build the mask.

## Cache schedule

- `prefix_cache` off: the original full-canvas batch, `llama_process` call,
  sampling and logs are unchanged; the new stats line exists only in the on
  branch.
- On: for every block step, if `step % R == 0` (or R=1 every step), clear the
  KV memory and run all 160 positions (refresh). Otherwise, remove only the
  active block range with `llama_memory_seq_rm` and call `llama_process` with
  only the active 32 positions at their absolute positions. The other 128
  positions (prompt + committed + future masked blocks) stay frozen from the
  last refresh. This implements the revision-1 frozen set.
- R=1 therefore clears and recomputes the same 160-position set every step
  through the KV graph. It is the host parity anchor, not a quality candidate.
- Active-step logits are 32 rows; `get_logits_for_pos` subtracts `block_start`
  only in that branch. Prefix-cache mode rejects CFG and `shift_logits=true`,
  where the legacy row mapping would not hold.
- Stats are printed only when on:
  `diffusion prefix-cache stats: R=... refresh_calls=... refresh_rows=...
  refresh_time_ms=... active_calls=... active_rows=... active_time_ms=...
  graph_reused=... graph_reallocs_same=... graph_reallocs_diff=...`.
  The forward types are timed around `llama_process`; graph reuse is read
  from `llama_perf_context`. The frozen probe JSON is left unchanged.
- Two graph shapes are expected: 160-token refresh and 32-token active. The
  stats line and host R=32 smoke check must show `graph_reallocs_diff=0`.
