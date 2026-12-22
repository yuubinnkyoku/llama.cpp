# W7: iLLaDA block-wise prefix KV cache (revision 1)

- Date: 2026-12-22 to 2026-12-23 (JST).
- Branch: `codex/llada-w0-arch`; base `0a7d41124` (the accepted W7
  precondition report), source commit **`dee123ff9`**. This report and
  `evidence/` follow in the report commit.
- Device: NX741J, board serial `324753221196`, transport
  `100.108.106.81:5555` (Tailscale); all W7 device operations were made through
  `gate with --project llada --min-mem 7` with no `--timeout`.
- **DSH adoption verdict: NOT ADOPTED under the pre-frozen criteria.**
  The R=32 candidate meets the quality checks at the DSH-review level
  (8/8 natural, 2-run hash equal); Vibe still must make its direct read and
  final judgment. The speed criterion fails: median paired wall improvement is
  **-10.36%**, far below the required +30%, and the same-session on-arm wall
  median is **32,815 ms**, above 25 s. No production preset or Box change was
  made.

| pre-frozen requirement | measured | DSH result |
| --- | --- | --- |
| quality: 8/8 natural, 2-run hash equal | R=32: 8/8 machine natural, 8/8 DSH manual natural, all 8 repeat hashes equal | DSH quality gate met; Vibe direct read pending |
| speed: median paired wall improvement >= +30% | **-10.36%** (median -3,185 ms); 0/16 positive pairs | **FAIL** |
| 25 s target: same-session on wall median <= 25,000 ms | **32,815 ms** | **FAIL** |
| overall | quality candidate passes at DSH level; speed condition fails | **not adopted / negative close** |

No R16 or R8 fallback was run: the first candidate R=32 did not fail the DSH
quality check. R=1 was used only for the host parity anchor.

## 1. Task A: implementation and preconditions

### Precondition confirmed earlier

`examples/diffusion/diffusion.cpp` adds all `params.max_length` = 160 tokens to
every baseline step batch, so the earlier "every step is a full canvas"
precondition is correct. The initial W7 stop report found that
`src/models/llada.cpp` used `build_attn_inp_no_cache()` and that
`llama_model::create_memory` returned nullptr for LLaDA; that report was
accepted by revision 1 and the scope was extended. The pre-implementation diff
surface and design note is `evidence/w7-20261222-design-note.md`.

### Final diff surface (10 files, +161/-7 source lines)

| file | change |
| --- | --- |
| `include/llama.h` | new `llama_context_params.diffusion_prefix_cache`, default false |
| `src/llama-cparams.h` | internal flag |
| `src/llama-context.cpp` | assign/validate the opt-in flag (LLaDA, non-causal, `n_seq_max==1`), conditionally create a plain `llama_kv_cache` (the model's default memory is null), set the batch-allocator position-reuse opt-in; default initializer false |
| `src/models/llada.cpp` | when flagged, `build_attn_inp_kv()` + the existing KV overload of `build_attn`; otherwise the original `build_attn_inp_no_cache()` path is unchanged |
| `src/llama-batch.h`, `src/llama-batch.cpp` | one bool + one guard in the non-M-RoPE position-consistency check (see 1.1); this is the only addition beyond the initially listed surface |
| `examples/diffusion/diffusion.h` | two new `diffusion_params` fields |
| `examples/diffusion/diffusion.cpp` | validation, prefix/active cache schedule, active-row logits mapping, per-type timing/count logging and graph-reuse stats |
| `examples/diffusion/diffusion-cli.cpp` | `--diffusion-prefix-cache` and `--diffusion-cache-refresh <R>`; set the context opt-in; print the on-only params |
| `examples/diffusion/README.md` | two lines documenting the flags |

`src/llama-graph.*` did not need changes: the existing
`build_attn_inp_kv()` and KV `build_attn` take Q/K/V and build the mask through
the ordinary cache path. No shared attention function was modified, and no
other architecture selects this path. No ggml, hexagon, conversion, probe
source or Box changes were made.

### Schedule implemented

- Default off: original full-canvas batch, `llama_process` call, logits path,
  sampling and output. The stats line exists only when the flag is on.
- On: for a block step `s` (local to the block):
  - if `s % R == 0`: `llama_memory_clear` and a **refresh forward** of all 160
    positions;
  - otherwise: `llama_memory_seq_rm(mem, 0, block_start, block_end)` and an
    **active forward** of only the 32 active positions, at their original
    absolute positions. Their K/V are rewritten into the cache; all other 128
    positions (prompt, committed blocks and future masked blocks) stay frozen
    from the last refresh.
- R=1 is thus full-refresh on every step. R=32 is the block-boundary-only
  candidate used in the quality and speed runs.
- The active step's logits pointer is indexed by `pos - block_start`. CFG and
  `shift_logits=true` are rejected for this mode; the W4.1/W7 conditions are
  `shift_logits=false`, temp0, greedy.
- No variable graph shape: the run logs show `graph_reallocs_diff=0` in all 16
  quality candidate runs and all 32 paired-session runs; graph reuse increases
  on both the 160-token refresh shape and the 32-token active shape.

### 1.1 Active-position replay fix found during host validation

The first host full-window smoke after the initial implementation had all
active forwards rejected before graph compute with:

```
the tokens of sequence 0 in the input batch have inconsistent sequence positions
... X = 159 ... starting Y = 32
```

`llama_batch_allocr::init` enforces `Y == X + 1` for single-position batches.
After removing the active block's KV cells from the middle of the cache, the
still-present future masked cells make X=159; re-inserting the active block at
Y=32 is legal for the slot allocator but rejected by that append-only check.
Those first runs (and the R16/R8 host pre-screen attempts made at that time) were
**invalid and are not acceptance data**.

Fix: the minimal LLaDA-only `llama_batch_allocr.allow_reused_positions` bool
(skip the append-only Y check only for contexts with this opt-in), set by
`llama_context` from the same context flag. This adds `src/llama-batch.h` and
`src/llama-batch.cpp` to the original diff plan. After the fix the full-window
host R32 math run produced a natural, correct (`42`) answer, and the device
results below were collected. The unmodified default path still has the
original check.

## 2. Host parity (R=1 anchor) and default-off regression

Both runs used the W2 host anchor protocol: Q6_K (and IQ4_XS) on CPU,
`-ngl 0 -t 16 -c 128 -b 64 -ub 64`, math prompt (32 input), block32, steps16,
algorithm4, greedy, temp0, seed1234; no early-stop. The input/state hashes below
use the same `output_tokens[n_input:]` SHA256 as W0.1/W2.

| host arm | Q6_K hash | IQ4_XS hash |
| --- | --- | --- |
| default off (`--diffusion-prefix-cache` absent) | `8a24eb62...` | `8a24eb62...` |
| R=1 on (`--diffusion-prefix-cache --diffusion-cache-refresh 1`) | `8a24eb62...` | `8a24eb62...` |

**Default-off host regression PASS.** Both off arms equal the frozen
`8a24eb62cb7ce6084bc1104ec447ff82fc946ec0f14f1d460bf5cb5d7583e4c6`.
The device default-off W4.1 128-token math anchor also passes after the W7
build: **`3bc4772c4c3dc4ab7f165d36c577e29b43796fa76661178c58e295a3143c279e`**,
n_forward=129, n_output_tokens=128, rc=0, wall=26,580 ms, peak_swap=0.
(Evidence `w7-20261223-default-off-validation.json`.)

**R=1 host parity PASS for both quantizations.** For each of the two off/on
pairs the validator compared and found exactly equal:

- `input_tokens`, `output_tokens` (both the same `8a24...` hash),
- all 9 `step_tokens` arrays (state after each step),
- all 8 `greedy_selections` entries (step, positions, tokens, confidences,
  top1/top2 logits),
- all `greedy_candidates` entries,
- `n_forward` (9).

The R=1 stats line on both quantizations: `refresh_calls=9`, `refresh_rows=576`
(9 x 64), `active_calls=0`, `graph_reallocs_diff=0`. Thus R=1, which uses the KV
path for every step, selects the same trajectory as the current off path. This
is the W0.1 selection-trajectory criterion. The old W2 JSON has the same final
hash but not the same historical `greedy_selections`/`step_tokens` as the
current off build; those old fields are recorded only as observations and are
not the W7 anchor. W7 compares the same-build off and R=1 runs.

Evidence: `w7-20261222-host-parity.json`, the `w7_20261222_*host*` and
`w7_20261223_0042_hostfull*` logs, and the host pre-screen logs. The post-fix
host full-window R=32 pre-screen (8 prompts) was also 8/8 machine natural; it is
supplementary and not the device acceptance gate.

## 3. Task B: device quality gate, R=32

One gate session: acquired 02:20:54, quality runs ended 02:36:29 JST. For each
of the 8 prompts, the same session ran one current-off run, then on-r1 and on-r2;
24 runs. Off is the W4.1 on configuration (early-stop on, no prefix flags); on
adds `--diffusion-prefix-cache --diffusion-cache-refresh 32`. All runs: IQ4_XS
SHA256 `c219c4e3...`, block32, steps160, c192, ub160, ngl33, algorithm4, greedy,
temp0, seed1234, `--diffusion-early-stop`. All 24 rc=0, no decode errors, max
peak_swap_kb=54,272.

`hash` columns are complete SHA256 values. `on hash` is identical for r1 and
r2; `r1==r2` is true for all 8. All 8 off hashes and n_forward values match the
W4.1 on reference.

| prompt | off n_fwd/out/eos | on n_fwd/out/eos | on hash (r1 == r2) | DSH manual |
| --- | --- | --- | --- | --- |
| math | 96/67/66 | 96/92/91 | `c3aef55620908f9c10deb861752ac22105aebd16c9332760f0e6c5559df2c0dc` | natural |
| code | 129/128/-1 | 129/128/-1 | `fdb3e757daaffda2ac95f0b13a2d02e225c61110c79674960f64f0fc0c6ee76c` | natural |
| chat | 96/91/90 | 128/110/109 | `5e2f5e5952b769470416eb595e6f23fd25e70fcafe9c10aca42924f872c2a0c9` | natural |
| math2 | 129/128/-1 | 129/128/-1 | `391c5201d18618040262dce663b2f384afdd8883fe9a00a3219835fadfcd5d94` | natural |
| explain1 | 129/128/-1 | 129/128/-1 | `d0fbfecb65a986699fa602d3d95dc6ce19d37e9ec87f4166112f2c48025ad47c` | natural |
| dialogue2 | 129/128/-1 | 129/128/-1 | `ace85c420f9647871030a4f10ba319135bbef09d07354b334a8faf832422842d` | natural |
| code2 | 129/128/-1 | 129/128/-1 | `413e16698fbc2fcafddb7f68cac6f14654b86eda34a5a2e3b284795af4c5297d` | natural |
| knowledge1 | 64/58/57 | 96/71/70 | `5cbbaf6c1b4c065d7d7e3418ffe660ef20452511a5b0581cb276a246e6f24a6a` | natural |

- Mechanical flags: **0 on all 16 on-runs and all 8 off-runs**
  (`evaluate_quality.py` W2-style metrics); no mask token remains in any
  generated answer.
- DSH manual read: **8/8 natural** on the full on-r1 texts. Details: math has
  the correct answer 42; knowledge1 has the correct fact Paris; chat is a
  concise natural greeting; code gives a coherent Python function discussion;
  math2 shows correct arithmetic reasoning; explain1 explains Rayleigh
  scattering; dialogue2 gives practical missed-train steps; code2 explains
  `s[::-1]`. The no-EOS prompts end at the fixed 128-token window, exactly the
  same evaluation convention as W4.1; they are not collapsed.
- Answer comparison (off -> on): math **42 -> 42** (both candidate repeats 42),
  knowledge1 **Paris -> Paris** (both repeats Paris). All 8 off hashes are the
  W4.1 on hashes; all 8 off→on hash pairs are intentionally different because
  this is an approximation.
- **DSH manual-natural count: 8/8; repeated hashes 8/8; quality candidate at
  DSH level: PASS.** Vibe's direct read of the 8 texts and final judgment are
  still required. The 8 full texts are in
  `evidence/w7-20261223-quality-r32-texts.md`; the machine-readable rows are in
  `evidence/w7-20261223-quality-r32-validation.json`.

Because R=32 meets the DSH quality gate, the fallback R16/R8 candidates were
not run. R=1 was not used for quality.

## 4. Task C: same-gate-session 32-run paired speed comparison, R=32

One gate session: acquired 02:38:38, runs ended 03:00:20 JST. Exactly 32 runs =
8 prompts x `{off, on(R=32)}` x 2 rounds. Per prompt the two arms are adjacent;
round1 is off then on and round2 is on then off (counterbalanced). All 32 rc=0;
max peak_swap_kb=54,656; every run has an individual held-gate status snapshot.
The two arms are the same conditions as the quality gate above; on has the two
prefix flags.

All 16 off runs match both the W4.1 on hash and n_forward (16/16). All 16 on
runs match the quality candidate's hash and n_forward (16/16); all on hashes
repeat between rounds. Per-prompt/wall numbers follow. "gain%" is
`(off wall - on wall)/off wall`; negative means slower.

| round | prompt | off wall ms | on wall ms | wall gain% | off internal ms | on internal ms | off fwd | on refresh/active | off full ms/fwd | on refresh ms/fwd | on active ms/fwd |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | math | 24590 | 25680 | -4.43 | 15215.5 | 17241.2 | 96 | 3 / 93 | 131.7 | 189.1 | 147.9 |
| 1 | code | 28630 | 32810 | -14.60 | 20211.0 | 23816.8 | 129 | 5 / 124 | 130.6 | 170.4 | 154.1 |
| 1 | chat | 25620 | 32760 | -27.87 | 16070.8 | 23467.9 | 96 | 4 / 124 | 137.1 | 179.6 | 154.7 |
| 1 | math2 | 30800 | 32800 | -6.49 | 21446.9 | 23269.9 | 129 | 5 / 124 | 137.0 | 170.4 | 155.1 |
| 1 | explain1 | 30760 | 38250 | -24.35 | 21019.1 | 24756.3 | 129 | 5 / 124 | 137.7 | 195.7 | 160.7 |
| 1 | dialogue2 | 36060 | 39110 | -8.46 | 24178.9 | 25669.7 | 129 | 5 / 124 | 149.0 | 194.7 | 159.7 |
| 1 | code2 | 30780 | 33920 | -10.20 | 21476.9 | 24377.5 | 129 | 5 / 124 | 137.5 | 172.3 | 155.1 |
| 1 | knowledge1 | 21510 | 27770 | -29.10 | 10318.2 | 18389.1 | 64 | 3 / 93 | 136.7 | 197.5 | 155.8 |
| 2 | math | 25630 | 27720 | -8.15 | 16510.6 | 18178.2 | 96 | 3 / 93 | 139.0 | 195.2 | 155.4 |
| 2 | code | 28670 | 33870 | -18.14 | 20090.0 | 24627.2 | 129 | 5 / 124 | 133.3 | 172.1 | 157.0 |
| 2 | chat | 22560 | 31730 | -40.65 | 14982.1 | 22051.2 | 96 | 4 / 124 | 134.3 | 161.3 | 148.6 |
| 2 | math2 | 30750 | 33830 | -10.02 | 21771.4 | 24336.1 | 129 | 5 / 124 | 137.6 | 173.3 | 155.8 |
| 2 | explain1 | 30770 | 33980 | -10.43 | 21670.6 | 24425.2 | 129 | 5 / 124 | 137.7 | 169.9 | 155.1 |
| 2 | dialogue2 | 30750 | 32820 | -6.73 | 21024.8 | 23570.9 | 129 | 5 / 124 | 136.5 | 173.0 | 153.8 |
| 2 | code2 | 30730 | 33890 | -10.28 | 21665.3 | 24269.2 | 129 | 5 / 124 | 137.8 | 179.0 | 154.6 |
| 2 | knowledge1 | 19460 | 27690 | -42.29 | 10609.6 | 18150.4 | 64 | 3 / 93 | 138.7 | 211.3 | 155.0 |

Aggregate (all numbers computed from the 16 pairs, no selection):

- median paired wall improvement **-10.36%** (median -3,185 ms), mean -17.01%,
  range **-42.29% to -4.43%**, **0/16 positive**.
- off wall median **29,700 ms**; on wall median **32,815 ms**. The 25 s target is
  not reached (on median 7,815 ms above). Round1 medians: off 29,695 / on
  32,805 ms, wall gain -12.40%. Round2: off 29,700 / on 33,325 ms, gain -10.36%.
- off internal median 20,615.1 ms; on internal median 23,693.9 ms (median
  paired internal improvement -13.41%).
- Forward-type totals: off 1,802 full-canvas calls / 288,320 rows, weighted
  forward time 246,999.27 ms (137.07 ms per full call); on 70 refresh calls /
  11,200 rows plus 1,860 active calls / 59,520 rows. On weighted forward time
  = **300,879.40 ms** (refresh mean 179.95 ms/call; active mean 154.99 ms/call).
  On generated **128 more calls** than off (1,930 vs 1,802), because chat and
  knowledge1 emitted longer reasoning and required an extra block.
- Accounting: off internal total 298,261.67 = 246,999.27 forward +
  51,262.4 sampling. On internal total 360,596.82 = 300,879.40 forward +
  59,577.6 sampling + 139.8 ms residual. The measured on rows are only 24.5%
  of off rows (75.5% fewer), but a 32-row active forward costs 155.0 ms rather
  than 137.1 ms for a 160-row baseline forward, and a refresh costs 180.0 ms.
  The per-forward cost did not fall at all on HTP; it rose. Combined with the
  extra blocks, this fully explains the negative gain: **forward calls x
  per-forward time gives 300.9 s vs 247.0 s** (before sampling).
  The hypothesized 40-60 ms active forward was not observed.
- All 16 on runs had `refresh_calls + active_calls == n_forward`,
  `refresh_rows=160 per refresh`, `active_rows=32 per active`, and
  `graph_reallocs_diff=0`; no variable-shape graph rebuild occurred.
- The pre-frozen speed criterion is therefore **FAIL**, and because adoption
  requires both quality and speed, DSH recommends **not adopting**. This is not
  a post-hoc threshold: the criterion was fixed at +30% before the run.
  The 25 s target is reported as **not achieved**, not as an adoption basis.

## 5. Gate state, sdot, device state

- `--project llada --min-mem 7` was used for every device action; no
  `--timeout` was supplied. The per-run gate-status snapshot counts are:
  quality 48 snapshots (24 accepted runs before+after), paired 64
  snapshots (32 before+after); all 112 show
  `lock: HELD project=llada` and `token: llada`. In addition the default-off
  run has before/after snapshots, and the final cleanup gate is held.
  `evidence/w7-20261223-gate-status-validation.json` records the check.
  No GATE_LOST or GATE_TIMEOUT exists in the W7 logs; no decode error exists
  in any accepted quality/speed log.
- Representative status at the R32 quality start/finish (the full per-run
  snapshots are in the gate logs):
  `== NPU gate status 2026-12-23 02:20:58 ==`,
  `lock: HELD project=llada pid=756 since=2026-12-23 02:20:54`,
  `token: llada pid=756 at=2026-12-23 02:20:55`,
  `mem: MemAvailable=8 GB (9376660 kB)`;
  at finish `02:36:29`, same HELD/token, `mem 9 GB (9944892 kB)`.
  Speed session: HELD llada pid=467 from `02:38:38` to after the last run;
  at `03:00:20`, `mem 9 GB (9865776 kB)`.
  After cleanup at `03:02:47`: `lock: free`, `token: (none)`,
  `mem: MemAvailable=9 GB (9583264 kB)`.
- Actual serial used: `100.108.106.81:5555`; board `324753221196`; model
  `NX741J`. `adb devices -l` at preflight also listed a second endpoint
  `192.168.55.28:5555` with the same model; nothing was sent to it (every
  command used `-s 100.108.106.81:5555`).
- sdot count: **1,120** (libggml-cpu SHA256
  `84a767b66d6caa46d9ea5ae892285ff3e888e2581d0a535868ae9f615da0db26`);
  `evidence/w7-20261222-sdot.txt`.
- Screen original recorded at `02:18:59` from the device:
  `screen_off_timeout=30000`, `stay_on_while_plugged_in=0` (file
  `/data/local/tmp/llada/w7_screen_original_20261222.txt`). W7 set
  14400000/15 during the runs; after all runs it restored 30000/0. After the
  restore command the post-restore gate showed `mWakefulness=Dozing`, 30000/0,
  and the final gate status was free (03:02:47). No IME change was made in W7.
- Device binaries after W7: `llada-token-probe` SHA256
  `d33e2bb8dafdfec497bd5dfe2327772580f85621a93b1bb3ff5699ddaf2a1725`
  (rebuilt executable; wrapper source unchanged), `libllama.so`
  `05acfd414f869d23bbc020359258afe983f5724abe50340cb52739a1ba1a0cf7`,
  `libllama-common.so` `5e90159c349741fd4cfa39728b9d7c674470c8f2ea0b6fb0c1a4b152df2b27ce`,
  model `c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346`.
  Before the W7 push, the probe was `00151e...` and libllama was
  `af0ca680...`; the push log verifies old/new hashes. No probe source/JSON
  fields were changed. No token clear was run.
- The W7 run waited through repeated `GATE_MEM_LOW` (exit 76) events while
  MemAvailable was below 7 GB (owner apps plus another project c97), then
  waited behind c97 on the gate; when the gate succeeded at 02:18:55,
  MemAvailable was 10 GB. These waits did not end the task, and no lock was
  bypassed. The logs are in `w7-20261223-logs/`.

## 6. Deviations and self-report

1. **Unplanned active-position batch fix.** The initial host full-window
   R=32/R=16/R=8 pre-screen runs after the first implementation failed
   `llama_batch_allocr::init` with the inconsistent-position error on every
   non-final block; those host outputs are invalid and excluded. The fix adds
   `src/llama-batch.h` and `src/llama-batch.cpp` to the pre-reported diff
   surface (1 bool + 1 condition), is enabled only by the W7 context flag, and
   leaves the default check unchanged. The design note records this addition.
2. **Host setup mistake (not an app input).** One host attempt passed the
   already-templated 119-byte math prompt to the host token probe and therefore
   got n_input=39. The next run used the raw 83-byte prompt and produced n_input
   = 32 and the frozen 8a24 anchor. No device acceptance run used the wrong
   prompt. (The templated prompt is only the offline tokenizer reference; the
   CLI applies the iLLaDA chat template.)
3. **Gate memory waits.** Five 30-minute preflight attempts ended exit 76 while
   MemAvailable stayed ~4-6 GB. The final attempt queued behind project c97
   and succeeded only after c97 released (02:18). Wait logs are preserved; all
   device accesses were gated. The retry was to continue waiting, not to lower
   `--min-mem` or use `--timeout`; no token clear.
4. **W2 old trajectory observations.** The old W2 `greedy_selections` and
   `step_tokens` files predate subsequent W3/W4/W5 numeric changes; they are
   not byte-equal to the current off run although their final token hash is
   still 8a24. W7 uses current same-build off vs R=1, as required by W0.1; this
   is not a W7 mismatch.
5. **Extra host full-window pre-screen.** After the batch fix, all 8 prompts at
   host full window (IQ4_XS, R32) were also machine natural, with math=42 and
   knowledge1=Paris. These are supplementary only and not used as the device
   quality gate or speed result.
6. No other deviation: no q6/Box/probe-source/ggml/hexagon changes; no adoption;
   no `07-production-preset.md` edit.

## 7. Evidence index

- `evidence/w7-20261222-design-note.md` - precondition, planned diff surface,
   cache schedule, and the later batch-allocator correction.
- `evidence/w7-20261222-precondition.md`, `w7-20261222-precondition-facts.json`,
   `w7-20261222-gate-status-no-run.log` - the original W7 stop at the
   no-cache graph precondition (before revision 1).
- `evidence/w7-20261222-host-parity.json` - host default-off and R=1 parity
   checks for Q6_K and IQ4_XS; `w7-20261223-default-off-validation.json` - the
   device 3bc hash regression; `w7-20261222-sdot.txt` - sdot 1120.
- `evidence/w7-20261223-quality-r32-validation.json` and
   `w7-20261223-quality-r32-texts.md` - all 24 device quality runs, all 8
   full texts, hashes, manual labels, and answers. The paired validation and
   per-run data are in `w7-20261223-paired-r32-validation.json`.
- `evidence/w7-20261223-gate-status-validation.json` - per-run gate snapshot
   check (24+24 and 32+32 held snapshots).
- `evidence/w7-20261223-device-quality-r32/` (72 files),
   `w7-20261223-device-paired-r32/` (96 files),
   `w7-20261223-device-default-off/` (3 files), and
   `w7-20261223-logs/` (70 W7 logs) - raw JSON/log/metrics, gate logs, host
   parity logs, pre-screen logs and wait logs.
- Source commit: **`dee123ff9`** (10 files, +161/-7). No production preset,
   Box or backend changes.

**DSH recommendation to Vibe:** treat R=32 as a DSH-quality-passing candidate
pending Vibe's direct read; do not adopt because the pre-frozen speed gate
failed (median paired wall gain -10.36%, on wall median 32,815 ms).
