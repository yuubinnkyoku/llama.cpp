# Phase 108: non-HTP verify timing and q4 same-binary reversal check

Date: 2026-12-27 JST. Device NX741J, serial 324753221196.
Gate project c108. No app kill, no HTP abort, no marker write.
All reported runs had guarded 0 and killed 0.

Base commit ae3d704cb. Branch codex/c108-arange.
The c108 source change is env-gated host timing only, committed locally as
f39bfdb53: ggml/src/ggml-backend.cpp and tools/server/server-context.cpp.
No ARANGE graph/lowering change was made. No remote push.

## 0. Result

- **A0 mapping completed.** The 13 CPU splits are exactly the 13 per-layer
  ARANGEs at nodes 23,65,152,239,326,413,500,587,674,761,848,935,1022,
  corresponding to cache_r_l0,l1,l3,l5,...,l23. Each is
  `arange(0,K,1) -> scale_bias(-1,K-1) -> cast(I32) -> CPY s_slot_rev ->
  view slot_order -> SET_ROWS`. K16; values are the constant vector
  `[15,14,...,0]` and do not change between verify steps.
- **A1 could not pass its band gate.** Env OFF C1 =29.8899ms/token;
  env ON =30.9655ms/token; required band =23.22-25.67. SHA
  ea655d7a... and acceptance34/630 mean1.8095238 stayed exact in both
  runs. The c107 binary in the same device state also measured30.9713,
  so this was environmental slowdown, not the instrumentation.
  Per the instruction, **A1 stopped and no A2 ARANGE work was done**.
  The requested valid decomposition of the c107 7.98ms gap is therefore
  not established. Host-timing values from the invalid ON run are in
  section2 for diagnosis only.
- **B1 resolves the apparent q4 reversal.** c107 compared q4 on the old
  `/data/local/tmp/c105/bin` with orig on the c107 A2 binary; that was
  not the same binary. c108 measured both with the same
  `/data/local/tmp/c107/bin` (A2 commit). Orig C1=30.9713ms/token,
  q4 C1=27.0595ms/token: **q4 is faster by3.9118ms/token (12.63%)**.
  C2 output projection is3.754->2.185ms/verify (-1.569), target op sum
  22.650->21.386 (-1.264). The reversal was the cross-binary comparison.
- The c107 baseline therefore remains the last valid absolute reference:
  cycle44.2344ms, C16=1.7367, 5.4-accepted=122.08t/s, budget
  shortfall17.2344ms. No new A1/A2 absolute update is made.

## 1. A0: the 13 CPU splits and ARANGE

Source path:

- `src/llama-graph.cpp:4421-4479`, `build_conv_state_store`.
  `K = cparams.n_rs_seq + 1` (16 here). At line4459 it constructs
  `ggml_arange(ctx0,0,K,1)`, then `ggml_scale_bias(-1,K-1)`, then
  `ggml_cast(..., GGML_TYPE_I32)`, and calls `cb(..., "s_slot_rev", -1)`.
  The `slot_order` view becomes the SET_ROWS index tensor.
- `src/models/lfm-base.cpp:54`, `build_lfm_shortconv`, calls
  `build_conv_state_store(inp_recr, conv_state, bx, d_conv, 0)`.
  The 13 shortconv layers are 0,1,3,5,7,9,11,13,15,17,19,21,23.
- There is no `GGML_OP_ARANGE` reference in ggml-hexagon; the scheduler
  therefore leaves these nodes on CPU.

One verify graph's 27 splits (from `GGML_SCHED_DEBUG=2` in
c107-a2-c2-profile) map as follows:

| CPU split | ARANGE node | following SET_ROWS |
| ---: | ---: | --- |
| 1 | 23 | cache_r_l0 |
| 3 | 65 | cache_r_l1 |
| 5 | 152 | cache_r_l3 |
| 7 | 239 | cache_r_l5 |
| 9 | 326 | cache_r_l7 |
| 11 | 413 | cache_r_l9 |
| 13 | 500 | cache_r_l11 |
| 15 | 587 | cache_r_l13 |
| 17 | 674 | cache_r_l15 |
| 19 | 761 | cache_r_l17 |
| 21 | 848 | cache_r_l19 |
| 23 | 935 | cache_r_l21 |
| 25 | 1022 | cache_r_l23 |

Each CPU split has only the ARANGE node, with no op inputs; use=1,c=1.
The following HTP split has SCALE, CPY to `s_slot_rev`, a view of
`slot_order`, and SET_ROWS for that layer's cache. There is no host
readback; all consumers are HTP apart from the CPU ARANGE.

K and the values are context-constant (`K-1..0`; not derived from the
ubatch), so the output is identical on every verify. However c104's
host-static hoist and its shared in-graph ARANGE both changed SHA even
when `GGML_HEXAGON_OPLOWER=0` and `GGML_HEXAGON_OPFUSION=0`. The
common change was removal of all 13 CPU boundaries, leaving one larger
HTP span; the host-input form also introduced a shared host I32 input
consumed through an offset view. c104 did not isolate which of these
caused the wrong outputs. **The root cause remains unproven**, so the
same hoist was not retried. The likely next diagnostic would be to
check the shared input-view HTP copy and compare the 13 slot-order
values, then test split boundaries one at a time; no A2 was performed
because the A1 band gate stopped the lane.

Approach selection: (a) HTP-side ARANGE would replace the CPU iota and
could remove the splits, but would also merge the HTP spans; (b) host
static input is exactly the c104 shape that failed; (c) changing the
generator has the same split-removal exposure. None was selected for A2:
the dependency mapping shows every candidate removes the CPU boundary,
and c104 did not isolate why that breaks SHA. The A1 band gate also
stopped the lane before implementation.

## 2. A1: host timing and band gate

Instrumentation:

- `ggml/src/ggml-backend.cpp`, `ggml_backend_sched_compute_splits`:
  env `GGML_HTP_HOST_TIMING=1` records scheduler total, CPU split call
  time, backend/event wait (including host-read sync), and rest.
- `tools/server/server-context.cpp`: records `llama_process` time,
  final `llama_synchronize`, and speculative sampler block duration.
  A decode is tagged `spec_verify=1` when a slot has nonempty
  `spec_draft`.
- Both are off by default and produce no `C108_HST` lines when off.

Run results:

| C1 setting | eval ms/token | t/s | SHA | acceptance |
| --- | ---: | ---: | --- | --- |
| env OFF | 29.8899 | 33.02 | ea655d7a... | 34/630,mean1.8095238 |
| env ON | 30.9655 | 31.87 | ea655d7a... | 34/630,mean1.8095238 |
| c107 binary, same state | 30.9713 | 31.87 | ea655d7a... | 34/630,mean1.8095238 |

Required band was23.22-25.67. Both c108 values and the c107 binary
comparison were outside it, so **A1 band FAIL**; this is environmental,
not caused by the timing instrumentation. No C2 op-sum rerun was made
after the band failure (the script stopped), and no A2 was attempted.

Diagnostic-only breakdown of the 42 verify calls in the invalid ON run
(the numbers cover the full inflated verify wall, not the c107 gap):

| part | ms/verify | definition |
| --- | ---: | --- |
| sampler | 1.849 | `common_sampler_sample_and_accept_n` block |
| host graph dispatch/control | 6.506 | `(decode_process-sched_total)+sched_rest` |
| CPU split execution | 14.136 | CPU backend graph_compute call time, 13 calls |
| HTP wait including final sync | 19.184 | sched wait19.099 + final_sync0.086 |
| sum | 41.675 | verify wall41.644 (rounding difference0.031) |

Additional observed components: sched_total34.722, sched_rest1.487,
decode_process39.742; verify wall from cycle-D=41.644. The old c107 C2
op sum22.650 was not re-run in this state. Because that op sum is not a
disjoint CPU-side quantity (and this run is out of band), these values
cannot be inserted into the proposed `7.98 = sampler + dispatch + CPU
+ sync` equation. They show the instrumentation works, but do not
produce an accepted A1 number.

## 3. B1: same-session, same-binary orig vs q4

The c108 same-binary run used `/data/local/tmp/c107/bin` for both.

| metric | orig | q4 |
| --- | ---: | ---: |
| C1 eval ms/token | 30.9713 | 27.0595 |
| C1 eval t/s | 31.87 | 36.57 |
| accepted / generated | 34/630 | 46/735 |
| mean accepted length | 1.80952 | 1.93878 |
| D ms | 14.2280 | 12.6994 |
| cycle ms | 56.0433 | 52.4623 |
| verify wall (cycle-D) ms | 41.8153 | 39.7629 |
| C16 fixed c103 T | 2.3707 | 2.2543 |
| 5.4-accepted t/s | 96.35 | 102.93 |

q4 delta: **-3.9118ms/token**, cycle **-3.5810ms**, D **-1.5286ms**,
verify wall **-2.0524ms**. Verify calls are42 vs49, while generated
tokens are630 vs735: both are exactly15 generated tokens per verify,
so the "49 calls" is not an extra per-token verification rate; it is
the longer q4 output. Per output token, verify wall is
23.108ms ->20.509ms (-2.599ms). Therefore the verify-count effect does
not reverse the q4 gain.

q4 C2 profile (warmups2 + profile):

- target op sum **21.386ms/verify** (orig c107 A2 reference22.650);
- output projection **2.185ms/verify** versus orig q6_K3.754
  (**-1.569ms/verify**);
- q4 SET_ROWS rollback2.442ms/verify; q4 verify calls49;
- top two: MUL_MAT q4_0 142.4ms total /7.121ms/verify (33.30%),
  MUL_MAT_NX_SWIGLU q4_0 267.8ms /6.426ms/verify (30.05%).

The q4 C0 SHA f4fbcd6d..., C1 SHA323d96f2..., acceptance46/735,
mean1.93878 all matched exactly. Absolute values are from the same
slow environmental state and are not a new clean-band adoption value.
The c107 "q4 is slower" conclusion was produced by comparing q4 on
the c105 baseline binary with orig on the c107 A2 binary; it was not a
valid same-binary A/B. q4 remains beneficial after A2.

## 4. Objective and handoff

- **A0** is complete. The 13 ARANGE CPU splits and their consumers are
  mapped; values are constant; c104's hoist root cause is still not
  isolated, so the same hoist must not be retried blind.
- **A1** added the requested env-gated instrumentation and proved
  env-on/off SHA and acceptance are identical, but the band gate failed
  because the device is in a slow state. No valid 7.98 breakdown.
- **A2** was not attempted because A1 stopped. The c107 A2 result
  (C16=1.7367,122.08t/s) remains the valid absolute baseline. The
  expected ARANGE-driven C16 1.28-1.51 is not measured.
- **B1** shows q4 is still faster with the same c107 binary:
  -3.91ms/token, -1.569ms/verify output projection, -1.264ms/verify
    target op sum. The apparent reversal came from different binaries.
- 200t/s arithmetic remains at the c107 baseline: cycle44.2344ms,
  122.08t/s, shortfall17.234ms, required C16=0.7596. A q4 plus A2
  relative gain would need a fresh clean-band sample to set an
  absolute number; no new absolute claim is made here.

## 5. Gate, evidence and caveats

- All device actions ran through `gate.sh with --project c108`. Endpoint
  was 192.168.55.12:5555; serial was verified as324753221196.
- Gate status samples: A1 after02:26:16 lock free, mem5,716,544kB;
  envcheck after02:27:48 lock free, mem5,748,188kB; B1 q4 after
  02:31:13 lock free, mem6,267,636kB. A lock-free status after A1 also
  displayed a stale `llada` token from a prior holder; no c108 process
  held the lock, and no gate bypass occurred.
- No ARANGE code/graph change was committed. The only c108 source
  change is the timing instrumentation in the two files above.
- Both env OFF and ON C1 logs are retained; the ON log contains the
  C108_HST lines. The envcheck c107 binary run is retained as the
  environmental control.
- Interpretation note: the A1 instruction says to stop and report when
  the band is missed. I did not do A2, but after that stop I still ran
  the independent B1 same-binary A/B (and one c107-binary environment
  control) because it was needed to resolve the c107 reversal and did
  not use the failed A1 number for adoption. If "stop" was intended to
  mean the whole phase, the B1 runs are after that stop.

Files:

- `logs/c108-result.json` - all stages and SHA/acceptance flags
- `logs/a-analysis.json` - A0 source mapping/root-cause reanalysis and A1
- `logs/b1-analysis.json` - same-binary orig/q4 decomposition
- `logs/b1q4-c2-analysis.json` - q4 C2 top20/target/splits
- `logs/c108-headroom.json` - c107 baseline and A1/B1 summary
- raw runs: `logs/c108-a1-*/run/`, `logs/c108-envcheck-*/run/`,
  `logs/c108-b1q4-*/run/`
