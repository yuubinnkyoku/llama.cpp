# Phase 79: IQ3_S fix and the four type PR branch

Device: Snapdragon 8 Elite Gen 5 (nubia Z80 Ultra), Hexagon HTP v81, 16 GB.
Host build: section 9.1 recipe, PREBUILT_LIB_DIR=toolv19_v81, GGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm.

Every device step ran through the NPU gate (`gate.sh with --project 27b`), rc 0 only.
The fork standard libs stayed untouched: base d950aa96, cpu abecaf60, hexagon c9dadbde,
skel cdc628a9, and the restore was verified before and after each run.

## 1. Result

- IQ3_S is fixed and enabled. The bug was not in the tile decode: the tensor buffer was
  sized from the ggml row size, so the in place repack of the 456 B tile ran past the end of
  the buffer and damaged the next tensor. The probe that read the neighbour as the activation
  saw a damaged activation row, which is why only output column 0 was wrong.
- The four type PR branch `hexagon-iq-tiled` is built from the upstream master of the day
  (d80eed8d8) with one commit per type plus one docs commit. No PR was posted.
- Nothing from `iq2s-device-test/` is in the branch; `hexagon-iq2-tiled` is untouched.

## 2. Goal 1: IQ3_S raise

### 2.1 What Phase 78 left

Phase 78 narrowed the defect to "always output column 0, on both the HMX and the HVX path,
independent of the input", and ruled out the weights, the repack, the store and the k=0 `d`
slice. The remaining suspect was the activation tile content.

### 2.2 Root cause

`htp_tiled_row_size()` had no IQ3_S case, so it fell through to `ggml_row_size()`.
`get_alloc_size()` therefore reserved the flat ggml size while the DSP repacked into tiles:

- one IQ3_S tile holds 32 rows x 32 k and costs 456 B (`HTP_TENSOR_TILE_SIZE_IQ3_S`);
- the ggml blocks of the same 32 k cost 440 B, because the tile stores one scale byte per row
  while `block_iq3_s` keeps two scales per byte.

The gap is 16 B per 32 k, so a 64x256 tensor overflows by 256 B. `repack_kernel_iq3s_tiled()`
writes the tiles with a tight stride, so the last tile lands past the end of the buffer and
corrupts the start of the next allocation. In the probe that neighbour is `src1`, the
activation, and output column 0 reads the first activation row.

Measured on the device before the fix: `b_diff n=64 of 65536 first=0 last=63`, that is 64
floats = 256 B at offset 0 of `b`. The activation read back before the compute (`pre0`) held
the correct sine values, the same buffer read back after the compute held garbage. The same
probe on IQ3_XXS showed 0 corrupted floats, because a 392 B IQ3_XXS tile equals the ggml
blocks of 32 k (49 B per row).

### 2.3 Fix

Two files, `e53e6991c`:

- `ggml/src/ggml-hexagon/htp-repack.h`: add `GGML_TYPE_IQ3_S` to `htp_is_tiled_weight_type`
  and add the IQ3_S case to `htp_tiled_row_size`:

  ```
  if (type == GGML_TYPE_IQ3_S) {
      // one 456 B tile holds 32 rows x 32 k, so a row costs 456 / 32 B per 32 k
      const size_t bytes = (size_t) (ne0 / 32) * HTP_TENSOR_TILE_SIZE_IQ3_S;
      return (bytes + 31) / 32;
  }
  ```

- `ggml/src/ggml-hexagon/htp-kparams.cpp`: `case GGML_TYPE_IQ3_S:` in both the `MUL_MAT_ID`
  and the `MUL_MAT` branch of `htp_matmul_check_types` (~lines 1161 and 1217).

### 2.4 Evidence (branch `codex/c79-act-row`, HEAD 23cf0b4a5)

Identity probe (`M x K x N`, HMX and HVX path, `GGML_HEXAGON_MM_SELECT` 3 and 1):

| case | shapes | bad |
|---|---|---|
| iq3_s | 64x256x256, 32x256x256, 64x512x256, N=1, 8, 32, 64, 128x512x128 | 0 of 8192 (0 of 16384 where N=256) on both paths |
| iq3_xxs (regression) | 64x256x256 | 0 of 16384 on both paths |

test-backend-ops `MUL_MAT`: iq3_s 48/48, iq3_xxs 46/46, iq2_s 46/46, iq2_xs 46/46,
iq2_xxs 56/56, all PASS, no FAIL row.

27B (Qwen3 27B IQ2, V=1 verbose run, ngl 44, 128 prompt tokens):

- splits 73 (141 with the three types of Phase 77, 262 on plain master).
- TOKEN ids 3404 / 3655 / 364 / 11, identical to the CPU run (ngl 0, splits 1). Logits
  HTP 22.1655388 / 22.5512333 / 25.1756325 / 25.000948 against CPU
  22.1513119 / 22.5931625 / 25.1360302 / 25.0044041.
- per type offload on the verbose run: iq3_s 53/22, iq3_xxs 72/22, iq2_s 43/18,
  iq2_xs 26/20, iq2_xxs 25/34, bf16 64/32, q2_K 29/12, q4_K 7/2, iq4_xs 13/14,
  iq1_m 2/18, iq1_s 0/7.
- swap: run a 988080 pages, run b 1667845 pages, both over the 1 GB per run rule, so no
  speed claim is made from them.

## 3. Goal 2: the four type PR branch

Branch `hexagon-iq-tiled` from `upstream/master` d80eed8d8 (2026-12-06). Rebase on the day's
master was checked first: among our files only `htp-kparams.cpp` (GDN and unary hunks),
`matmul-ops.c` (GLU refactor), `htp-ops.h` and `ggml-hexagon.cpp` (fusion rewrite) had moved,
and none of those hunks touch the tiled IQ code.

| commit | content | files | lines |
|---|---|---|---|
| 2e797c439 | hexagon: add tiled matmul for IQ2_XS | 16 | +575 -22 |
| 120bdf758 | hexagon: add tiled matmul for IQ2_S | 17 | +663 -139 |
| 8e2414700 | hexagon: add tiled matmul for IQ3_XXS | 17 | +496 -9 |
| 9bccdfd0f | hexagon: add tiled matmul for IQ3_S | 16 | +461 -17 |
| 976f09094 | hexagon: document the IQ2/IQ3 tiled weight layouts | 1 | +24 |

Branch total against upstream master: 21 files, +2057 -25. The IQ2_S commit carries the
`gen-iq2xs-tables.py` to `gen-iq2-tables.py` rename, so its delete count is the old generator.

Checks on the branch tree:

- `git diff upstream/master --name-only | grep iq2s-device-test` returns 0 lines.
- `git diff codex/c79-act-row --` is empty for `htp-repack.cpp`, `htp-repack.h`,
  `htp-tensor.h`, `matmul-internal.h`, `hvx-mm-kernels-tiled.h`, `hmx-mm-f16-kernels.h`,
  `matmul-hvx.c`, `matmul-hmx-f16.c`, `matmul-ops.h`: the tiled code of the branch is
  byte identical to the code that was measured in Phase 79 goal 1.
- The only differences to `codex/c79-act-row` are the four files that upstream rewrote in
  the meantime.

## 4. Device check of the branch build

Build (section 9.1 recipe, three targets, `build/pr` of the iqtiled worktree):
`BUILD_EXIT=0` for `ggml-cpu`, `ggml-hexagon` and `htp-v81`.

dotprod guard: cache `GGML_CPU_ARM_ARCH:STRING=armv8.6-a+dotprod+i8mm`, sdot 1120 (expected
1120), GUARD PASS. Negative control `armv8-a`: sdot 0, guard exit 1, as specified.

One gate, one lib set (`up79` = the branch build), rc 0 for every script:

- identity probe, mm_select 1 and 3: iq3_s 0 bad of 8192 (0 of 16384 for N=256) on the
  shapes 64x256x256, 32x256x256, 64x512x256, N=1, 8, 32, 64 and 128x512x128; iq3_xxs
  0 of 16384. The earlier runs on `codex/c79-act-row` gave the same numbers, and the tiled
  sources of the two trees are byte identical (section 3).
- test-backend-ops MUL_MAT: iq3_s 48/48, iq3_xxs 46/46, iq2_s 46/46, iq2_xs 46/46,
  iq2_xxs 56/56, no FAIL row.
- 27B, ngl 44, 128 prompt tokens, two runs and one CPU reference:

| run | splits | wall s | prefill ms | swap pages | TOKEN ids |
|---|---|---|---|---|---|
| a | 73 | 188 | 112727.3 | 1087201 | 3404 / 3655 / 364 / 11 |
| b (verbose) | 73 | 170 | 103355.9 | 1773418 | 3404 / 3655 / 364 / 11 |
| cpu (ngl 0) | 1 | 224 | 148218.6 | 1164353 | 3404 / 3655 / 364 / 11 |

  HTP logits 22.1642494 / 22.5535622 / 25.1203098 / 24.9531555 against CPU
  22.1513119 / 22.5931625 / 25.1360302 / 25.0044041. The two HTP runs agree bit for bit on
  the ids and the logits, and the ids match the CPU run.
  Both HTP runs swapped out more than 1 GB, so they are not used for any speed claim.

- restore: every run compared the skel and cpu hashes before and after (cdc628a9 and
  abecaf60, unchanged), and no run left a llama process behind.

## 5. PR body draft

Title: `hexagon: tiled matmul for IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S`

```
Adds 2.0 style tiled matmul paths for the four grid quant types, so their weights run on the
Hexagon HTP instead of the CPU.

On a Qwen3 27B IQ2 model (Snapdragon 8 Elite Gen 5, nubia Z80 Ultra, Hexagon HTP v81) the
graph splits drop from 262 on plain master to 141 with IQ2_XS, IQ2_S and IQ3_XXS enabled, and
to 73 with IQ3_S enabled as well. Splits were checked A/B/A (246 / 262 / 246) to make sure the
count follows the lib set and not the run order. The token ids of the host and the CPU run
match: 3404 / 3655 / 364 / 11.

Tiles (one tile is 32 rows x 32 k):

- IQ2_XS: 296 B, 256 B of index bytes, 32 B of scale nibbles, 8 B of d. 512 entry grid, 8
  skewed copies in VTCM, one vlut16 nibble table. The tile keeps the low 8 bits of each 10 bit
  index in one byte and the 2 high bits with the sign byte, so the IQ2_XXS gather works as is.
- IQ2_S: 328 B, 128 B of signs, 128 B of index low bytes, 8 B of d, 32 B of scales, 32 B of
  index high bits. Same gather and decode as IQ2_XS with a 1024 entry grid.
- IQ3_XXS: 392 B, 256 B of entry indices, 128 B of sign and scale words, 8 B of d. The 4
  magnitude bytes of an entry come from one word gather per tile; the scale and the 4 sign
  indices stay in one word per row.
- IQ3_S: 456 B, 256 B of entry indices, 128 B of signs, 8 B of d, 32 B of scale bytes, 32 B of
  index high bits. The index is 9 bits, so the low 8 bits come from the index byte and bit 8
  from the qh byte.

One size note: a 456 B IQ3_S tile holds 32 x 32 weights that take 440 B of ggml blocks,
because the tile stores one scale byte per row. `htp_tiled_row_size()` therefore needs the
IQ3_S case, else the in place repack writes past the tensor buffer and damages the next
tensor.

No environment gate: the types are in the tiled allow list and the kernels are the default
path when the tile fits VTCM.

Verification on the device:

- identity probe 0/8192 on 9 shapes over both the HVX and the HMX path, per type;
- test-backend-ops MUL_MAT: iq2_xs 46/46, iq2_s 46/46, iq3_xxs 46/46, iq3_s 48/48,
  iq2_xxs 56/56 (regression);
- 27B runs: splits 73, token ids equal to the CPU run, and the two runs of the final lib set
  agree.

Fixes #33828

Assisted-by: Mistral Vibe
```

## 6. Safety

- The fork standard libs stayed byte identical: base d950aa96, cpu abecaf60, hexagon c9dadbde,
  skel cdc628a9, hash 8259e4b0. `P79E_RESTORED` in every run compared the hashes of the skel
  and the cpu lib before and after.
- The main worktree `llama.cpp` was not touched (9 uncommitted files remain as they were).
  All work ran in `llama.cpp-c79` (goal 1) and `llama.cpp-iqtiled` (goal 2).
- `hexagon-iq2-tiled` was not touched.
- No server was left resident; every run closed its rpcmem and the gate released the lock.

## 7. Open items

- PR posting waits for the owner. The branch is pushed, the body sits in section 5.
- IQ4_XS (13 tensors on the device run) and IQ1_M (2) are the next candidates, IQ1_S has 0 on
  the host. They are outside this phase.
- Speed A/B still needs the owner's approval to stop the resident apps; the two runs of this
  phase both swapped out more than 1 GB and cannot be used for a speed claim.
