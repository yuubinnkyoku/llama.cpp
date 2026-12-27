# Phase 107: W8A8 small-M full-tile schedule and q4 clean-band confirmation

Date: 2026-12-26 JST. Device NX741J, serial 324753221196.
Gate project c107. No app kill, no HTP abort, no marker write.
All reported performance runs had guarded 0 and killed 0.

Base commit cc7f84c3c. Branch codex/c107-schedule created from
codex/c106-malign. The only source change is in htp-kparams.cpp,
committed locally as **ae3d704cb**.

## 0. Result

- **A1 branch found:** the sub-tile/full-tile split is the HMX pipeline
  boolean. `htp_kparams_solve_hmx_mm()` uses
  `htp_mm_hmx_pipeline(m_for_solver)`, whose threshold is `m > 32`.
  M16/M22 take the non-pipelined sub-tile schedule; M64 takes the
  pipelined full-tile schedule. This is a software schedule choice, not
  an m_align change. VTCM values 5879808 and3966976 are the solver's two
  layouts.
- **A2 works and is SHA-exact.** W8A8 M<=64 is now forced to the
  pipeline/full-tile schedule. Every M16 NX_SWIGLU line shows
  `vtcm 3966976` (was5879808). NX_SWIGLU q4_0 average is
  **438.6 ->263.7 us**; MUL_MAT q4_0 average **134.4 ->99.4 us**.
  Target verify op sum is **31.864 ->22.650 ms/verify**
  (**-9.214ms, -28.92%**), and splits stay27. c107 C1 clean SHA
  `ea655d7a...3a1e03` and acceptance34/630 mean1.8095238 are exact.
  C1 is 24.4453ms/token,40.38t/s; cycle44.2344ms, D13.6014ms,
  C16=**1.7367**, 5.4-accepted=**122.08t/s**.
- **B1 clean-band did not pass.** q4 C0/C1 SHA and acceptance are exact
  (f4fbcd6d...,323d96f2...,46/735,mean1.93878), but the gated q4 C1 was
  **33.2167ms/token**, outside the required18.5-22.6 band (reference20.5).
  Per the rule, B1 stopped without a reroll. **No new C2 was run and q4
  is not adopted as an absolute clean-band value.** c106's q4 C2
  numbers remain previous evidence only.
- Optional host perplexity: q4 differs by <0.1% from orig on the two
  repeated short corpora (Japanese1.0063->1.0069; English1.0086->1.0083).
  The absolute values are not representative because the short text
  was repeated to meet llama-perplexity's 1024-token minimum.

## 1. A1: exact schedule fork

Code locations:

- `ggml/src/ggml-hexagon/htp/matmul-ops.h:395-397`:
  `htp_mm_hmx_pipeline(uint32_t m) { return m > 32; }`.
- `htp-kparams.cpp:857`: `pipeline = is_matmul_id ? false :
  htp_mm_hmx_pipeline(m_for_solver);`.
- The W8A8 solver gets this boolean at `htp-kparams.cpp:923-935`.
  Its chosen `best_mc`, `best_nc`, `best_act_hvx`, and `best_vtcm_size`
  become kparams fields at `:966-972`.
- `matmul-ops.h:1234` keeps W8A8 `m_align=64` for both sides.
  `m_target` is64 for both M16 and M64. The only M-dependent fork that
  changes the solver is pipeline (`m>32`); m_rows differs, but both have
  mblocks=1 with mc=64, so it does not change the selected tile.
- `matmul-hmx-w8a8.c:1117-1119` reads `kparams->flags & HTP_MM_FLAG_PIPELINE`.
  Pipeline=true uses the piped W8A8 drivers
  (`hmx_w8a8_mm_nx_glu_2d_pipe` for NX_SWIGLU and the nx_2d pipe for
  MUL_MAT) with double-buffered weight/output and prefetch; false uses
  the sequential `*_2d_seq` drivers. The 64-row HMX dot tile is identical.

The two VTCM values are the solver's selected `best_vtcm_size`:
M16 no-pipeline ->5879808 (5.608MiB), M64 pipeline ->3966976
(3.783MiB). After the A2 change, all1008 M16 NX_SWIGLU q4_0 profile
lines have `hmx-w8a8+norm nhvx 8 vtcm 3966976`; the23 M22 prompt lines
also switched. This directly ties the vtcm change to the pipeline flag.

### Safety before build

M16 is already one full64-row tile, not a narrower hardware tile.
Pipeline=true had already been exercised for M33..63, which have the same
padding shape. Activation quantization is row-independent:
`hmx-mm-w8a8-kernels.h:1992-2030` keeps `vmax0..vmax3` and
`vd0..vd3` separately per row/group, and `valid_rows` zeroes invalid rows.
No scale is reduced across a row tile. Padded rows cannot change a valid
row's result. The build was therefore justified before measurement.

## 2. A2: small-M full-tile build

Source change: in `htp-kparams.cpp`, `pipeline` is now a mutable local;
after the kernel type is selected:

```
if (!is_matmul_id && htp_mm_kernel_is_hmx_w8a8(kernel_type) && m_for_solver <= 64) {
    pipeline = true;
}
```

No m_align, row-tile kernel, data layout, or SET_ROWS logic changed.

### C2 profile after two warmups

Target verify stats, c105 -> c107 (42 verify calls):

| op x src0 | c105 avg us | c107 avg us | c105 ms/verify | c107 ms/verify |
| --- | ---: | ---: | ---: | ---: |
| MUL_MAT_NX_SWIGLU q4_0 | 438.6 | **263.7** | 10.525 | **6.328** |
| MUL_MAT q4_0 | 134.4 | **99.4** | 6.583 | **4.870** |
| MUL_MAT q6_K | 6368.8 | **3754.0** | 6.369 | **3.754** |
| MUL_MAT+RMS_NORM+MUL q4_0 | 163.3 | 118.3 | 2.122 | 1.537 |
| MUL_MAT_NX q4_0 | 96.3 | 75.4 | 1.348 | 1.056 |
| SET_ROWS f32 | 133.6 | 136.6 | 2.404 | 2.458 |

- target op sum **31.864 ->22.650 ms/verify** (-9.214ms, -28.92%);
  OPBATCH32.512 ->23.304ms; graph timer0.705 ->1.355ms.
- **q6_K also uses hmx-w8a8 and also switched.** Its additional
  2.615ms/verify was not in Vibe's full-tile estimate; with NX_SWIGLU
  (-4.197) and q4_0 MUL_MAT (-1.713), it explains the extra total gain.
- fastpath_hits=**559**, reject_mdev_count=0 (c2 log, guard logger).
- splits=27 unchanged:120 assignments,22 x27 =14 HTP0+13 CPU,
  CPU nodes all ARANGE (286 total),98 x1.

Top20 (all target verify calls; per-verify is total/42):

| # | op | src0 | calls | total ms | avg us | ms/verify | share |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | MUL_MAT_NX_SWIGLU | q4_0 | 1008 | 265.761 | 263.7 | 6.328 | 27.94% |
| 2 | MUL_MAT | q4_0 | 2058 | 204.535 | 99.4 | 4.870 | 21.50% |
| 3 | MUL_MAT | q6_K | 42 | 157.669 | 3754.0 | 3.754 | 16.57% |
| 4 | SET_ROWS | f32 | 756 | 103.244 | 136.6 | 2.458 | 10.85% |
| 5 | MUL_MAT+RMS_NORM+MUL | q4_0 | 546 | 64.567 | 118.3 | 1.537 | 6.79% |
| 6 | MUL_MAT_NX | q4_0 | 588 | 44.339 | 75.4 | 1.056 | 4.66% |
| 7 | FLASH_ATTN_EXT | f16 | 462 | 30.120 | 65.2 | 0.717 | 3.17% |
| 8 | MUL | f32 | 1092 | 10.936 | 10.0 | 0.260 | 1.15% |
| 9 | RMS_NORM+MUL+ADD | f16 | 1428 | 10.920 | 7.6 | 0.260 | 1.15% |
| 10 | CONCAT | f32 | 546 | 9.874 | 18.1 | 0.235 | 1.04% |
| 11 | SSM_CONV | f32 | 546 | 8.601 | 15.8 | 0.205 | 0.90% |
| 12 | ROPE | f16 | 1134 | 7.716 | 6.8 | 0.184 | 0.81% |
| 13 | SCALE | f32 | 546 | 5.378 | 9.8 | 0.128 | 0.57% |
| 14 | RMS_NORM+MUL | f16 | 1176 | 5.365 | 4.6 | 0.128 | 0.56% |
| 15 | GET_ROWS | f32 | 630 | 4.245 | 6.7 | 0.101 | 0.45% |
| 16 | RMS_NORM+MUL+ADD | f32 | 546 | 4.193 | 7.7 | 0.100 | 0.44% |
| 17 | SET_ROWS | f16 | 1344 | 3.981 | 3.0 | 0.095 | 0.42% |
| 18 | MUL | f16 | 462 | 3.764 | 8.1 | 0.090 | 0.40% |
| 19 | CPY | f32 | 546 | 2.350 | 4.3 | 0.056 | 0.25% |
| 20 | SIGMOID | f16 | 462 | 1.381 | 3.0 | 0.033 | 0.15% |

### C1 clean / SHA proof

The first C1 sequence was protocol-incomplete: warm0 completed, but
warm1 hit an ADB-daemon outage before the CLI started (no run directory);
the following clean result (26.044ms) was therefore not used. The final
sequence was warm0 (completed rc0; console eval29.54ms, its pull failed
when adb restarted), warm1 (25.763ms), then gated clean:

- **24.4453ms/token,40.38t/s**; response SHA exactly ea655d7a...3a1e03.
- acceptance **34/630, mean1.8095238**, drafts42/19; exact c105.
- cycle =24.4453 x1.8095238 =**44.2344ms**;
  D=**13.6014ms**; C16=(44.2344-13.6014)/17.6383=**1.73673**.
- vs c105: C1 -4.893ms (-16.68%), cycle -8.854ms, C16 -0.365 (-17.36%),
  5.4-accepted throughput101.72 ->**122.08t/s**.

## 3. B1: clean-band q4 attempt

This lane used the pre-A2 c106 baseline binary `/data/local/tmp/c105/bin`
(commit cc7f84c3c) so its C2 reference3.374 is the c106 baseline. The
q4 model was SHA-verified on device as
**a31e26c390956bc5d1e0fdefe61d514a5b6709a2673cfe21a69c81993bd3064f**
(note: earlier c106 report had a one-character typo; this is the correct
64-character hash, and the c106 report was corrected).

Two warmups then gated C0 and C1:

- C0 T **16.1185ms**,55.99t/s; SHA f4fbcd6d...890d4 exact.
- C1 **33.2167ms/token**,29.79t/s; SHA323d96f2...12160 exact;
  acceptance46/735,mean1.93878,drafts49/26 exact.
- cycle64.3997ms, D15.2745ms, C16 fixedT=2.78514,5.4=83.85t/s.
- **Band FAIL:**33.2167ms is outside the required18.5-22.6 band
  (reference20.5). Per the rule: no reroll, stop. No C2 was run and no
  absolute q4 adoption is confirmed.

The c105 baseline remains the clean reference. c106's same-session q4
improvement remains evidence that q4 is beneficial relative to orig,
but this clean-band attempt did not reproduce the predicted absolute
20.5ms/token. The owner should treat q4 adoption as still conditional.

## 4. Optional perplexity

Host build llama-perplexity (c107 host build, CPU only; no device) was
run once per model/text after expanding the short texts to satisfy the
1024-token minimum. One512-token chunk was evaluated; the corpus was the
short paragraph repeated10x (Japanese) or12x (English), so absolute PPL
is low (~1.0) and not representative. Relative comparison is still
useful:

| corpus | orig PPL | q4 PPL |
| --- | ---: | ---: |
| Japanese (repeated) | 1.0063 +/-0.00171 | 1.0069 +/-0.00180 |
| English (repeated) | 1.0086 +/-0.00263 | 1.0083 +/-0.00257 |

q4 differs by <0.1%. This is a smoke quality check, not a general
quality proof.

## 5. 200 t/s arithmetic after A2

Using the protocol-valid A2 C1 and fixed c103 T=17.6383:

- cycle44.2344ms; 5.4 accepted tokens/pass -> **122.08t/s**.
- shortfall to27.0ms budget =**17.2344ms**; required C16=**0.7596**.
- C16->1.0 alone: cycle31.2397ms ->172.86t/s, still4.2397ms short.
- A2 by itself has recovered most of the expected "q4+full-tile" ~125
  t/s estimate; the q4 absolute add-on remains unconfirmed because B1
  failed the band.

## 6. Gate and method notes

- All device operations were via `gate.sh with --project c107`;
  `adb devices -l` was endpoint discovery only. No gate bypass.
- The initial C1 sequence's warm1 did not run because adb daemon was
  unavailable; C1 was repeated with a fresh two-warmup c1b sequence as
  described. This was a protocol recovery, not a performance re-roll.
- B1 first pass accidentally used m.LFM_DEV (orig model) despite the
  B1 label; it produced orig SHA and was archived under
  `logs/invalid-b1-used-orig/` and discarded. Two later attempts aborted
  at the q4 model-SHA precheck because the copied hash was63 chars
  (missing one hex digit); device hash was separately verified as the
  correct64-char value. After correcting the constant, the waiter
  completed the real q4 run. The extra waiters all exited on the
  B1_COMPLETE marker.
- A2 C2/split and C1b results are from the c107 build. The c105
  `fastpath_hits=559`/reject0, and SHA/acceptance, confirm no SET_ROWS
  regression.
- Gate status: A2 before02:41:56 free, after02:45:40 free mem6,822,940kB;
  C1B before/after02:48:30..02:50:01 free; B1 corrected before02:57:02
  free, after03:09:44 free mem9,429,624kB. The long B1 wait was behind
  llada holding the gate.

## 7. Handoff

- **A2 is a strong, SHA-exact win**: full-tile pipeline for W8A8 small M
  reduces target op sum from31.864 to22.650ms/verify and brings c105
  clean C16 from2.1014 to**1.7367** (122.08t/s at5.4). It also improves
  q6_K, not just NX_SWIGLU and MUL_MAT q4_0. Keep this source change.
  Local commit: ae3d704cb.
- m_align shortening remains closed (hardware64).
- q4 absolute adoption is **not confirmed**: B1 C1 band failed. Do not
  select a faster sample; the owner needs a new clean-band opportunity.
- Next performance candidates: remaining verify NX_SWIGLU6.33ms,
  MUL_MAT q4_0 4.87ms, q6_K3.75ms in A2. C16->1.0 from1.7367 needs
  another ~0.7367 T or equivalent.

## 8. Files

- `logs/c107-result.json` - build manifest, A2/C1B, B1 status and metrics
- `logs/a-analysis.json` - A1 source proof, safety, A2, B1/PPL summary
- `logs/a2-c2-analysis.json` - A2 target top20, op sums, splits
- `logs/c107-headroom.json` - c105-vs-A2 deltas and 200 t/s arithmetic
- raw: `logs/c107-a2-*/run/`, `logs/c107-b1-*/run/`
- PPL: `ppl/`, `logs/perplexity2.log`
- gate logs: `logs/gate-a2.log`, `logs/gate-a2-c1b.log`,
  `logs/gate-b1e-extra3.log`, `logs/gate-b1e.log`
