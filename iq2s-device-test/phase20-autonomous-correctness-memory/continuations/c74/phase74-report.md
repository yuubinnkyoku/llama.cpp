# Phase 74 - 上流マージ（実機試験なし・ビルド検証のみ）

**このブランチ `codex/c74-upstream` は実機未検証である。** 標準候補として扱ってはならない。
載せ替え判断は次フェーズの hash ゲート（NGL=44 / NGL=0 の新基準作成）と品質ゲート
（argmax 61/64 以上相当）の実施後にのみ行う。

| 項目 | 値 |
| --- | --- |
| 実施日 | 2026-12-05 |
| 作業 worktree | `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c74` |
| ブランチ | `codex/c74-upstream` |
| 基準 | `55bf17e13`（`codex/c72-decide` HEAD。`codex/c73-closure` は存在しないため指示どおり c72 を採用） |
| 取り込み件数 | **0 件（4 件すべて defer）** |
| ビルドゲート | **PASS**（3 ターゲット） |
| 実機 | **一切未使用**（adb 未接続、ゲート未取得、NPU 未使用） |

---

## §0 前提と制約の遵守

| 制約 | 状態 |
| --- | --- |
| adb 接続 / NPU / ゲート | 未実施 |
| 端末上の標準バイナリ（CPU `abecaf60`、基準 hash `8259e4b0`） | 未変更（端末に触れていない） |
| 端末上のモデル / スクリプト | 未変更 |
| master への直接コミット | なし（`codex/c74-upstream` のみ） |
| メイン worktree の未コミット 9 ファイル | 不変（`2717a9293` のまま、変更なし） |
| ビルドディレクトリ | 独立（`build/c74-base`、`build/c74-neg`）。標準ビルド資産を上書きしない |

作業は独立 worktree `llama.cpp-c74` のみで行った。メイン worktree には `git worktree add` 以外の操作をしていない。

---

## §1 結果の要約

**取り込みは 0 件。4 件すべて defer。** 理由は推測ではなく、cherry-pick の衝突出力と
コンパイルエラーの実測、および前提ファイルの生成元コミットの特定による。

| 優先 | 上流 sha | PR | 判定 | 実測した停止点 |
| --- | --- | --- | --- | --- |
| 1 | `ca123ba763` | #33166 | **defer** | 変更 6 ファイル中 4 ファイルが fork に存在しない（modify/delete 4 件） |
| 2 | `fb8774a79f` | #33741 | **defer** | `fatal error: 'htp-trace.h' file not found` |
| 3 | `bd9a15f6ad` | #33581 | **defer** | `fatal error: 'matmul-internal.h' file not found` |
| 4 | `c2d2fc6a10` | #33347 | **defer** | 40 パスが衝突（うち 21 は fork に存在しないファイル）。Op Fusion 一式が前提 |

4 件に共通する根は 2 つだけで、どちらも本フェーズの対象外と明示されている:

- **`643b0cdac` #30843**（Op Fusion rework, 2026-10-22）- 不採用クローズ済み
- **`e0f884d40` #32582**（ggml-hexagon 2.0 int-HMX, 2026-11-25）- 本フェーズの明示スキップ

加えて #33741 は **`e9a2a44fe` #31857**（`htp-trace.h`）、#33581/#33347 は
**`61dbf4922` #31954**（`iq2xxs-tables.h`）にも依存する。つまり #32582 だけを入れても
4 件は解けない。

### §1.1 fork に W8A8 経路が存在しないこと（実測）

| 確認 | 結果 |
| --- | --- |
| `grep -rn "W8A8\|w8a8" ggml/src/ggml-hexagon/` | **0 件** |
| `grep -rn "emit_int_hmx\|int_hmx_\|hmx_qf32_to_i32\|hvx_qf32_mul_sf_scalar"` | **0 件** |
| `opt_mm_select` 既定値（`ggml-hexagon.cpp:118`） | `2` = FP16 HMX -> HVX -> CPU |
| fork の HMX カーネル | `hmx-mm-kernels-tiled.h`（FP16）、`hmx-fa-kernels.h`（FP16）のみ |

4 件の payload はすべて「int-HMX W8A8 スタックの内部」を直すものなので、
fork には**置き場所そのものが無い**。これが defer の本質的な理由である。

---

## §2 依存マップ（実測）

各欠落ファイルの生成元を `git log --diff-filter=A` で特定した。

| 欠落ファイル | 生成元 | 日付 |
| --- | --- | --- |
| `htp-kparams.cpp` / `.h` | `643b0cdac` #30843 | 2026-10-22 |
| `htp-common.h`, `htp-fusion.cpp/.h`, `htp-lower.cpp`, `htp-opnode.cpp`, `htp-repack.cpp/.h` | `643b0cdac` #30843 | 2026-10-22 |
| `hmx-int-utils.h`, `hmx-fa-w8a8-kernels.h`, `hmx-mm-kernels-tiled-int.h`, `hmx-mm-kernels-tiled-fp.h` | `e0f884d40` #32582 | 2026-11-25 |
| `matmul-internal.h`, `matmul-hvx.c/.h`, `matmul-hmx-f16.c/.h`, `matmul-hmx-w8a8.c/.h` | `c2d2fc6a10` #33347 | 2026-11-30 |
| `hmx-mm-f16-kernels.h`, `hmx-mm-w8a8-kernels.h`, `hmx-w8a8-utils.h`, `hmx-fa-fp16-kernels.h`, `hmx-fa-w8a8-kernels.h` | `c2d2fc6a10` #33347（`-int` / `-fp` / `hmx-fa-kernels.h` からの rename を含む） | 2026-11-30 |
| `htp-trace.h` | `e9a2a44fe` #31857 | 2026-11-07 |
| `iq2xxs-tables.h` | `61dbf4922` #31954 | 2026-11-13 |

依存グラフ（上が前提）:

```
#30843 Op Fusion ---> htp-kparams.cpp / htp-fusion / htp-lower / htp-repack
#32582 hexagon 2.0 --> hmx-int-utils.h / hmx-fa-w8a8-kernels.h / tiled-int, tiled-fp
        |
        +--> #33347 (rename と matmul 分割、FWHT-32)
                 |
                 +--> #33741 (FA 最適化、hmx-fa-fp16-kernels.h を使う)
                 +--> #33581 (fused GLU / rescale W8A8、hmx-mm-w8a8-kernels.h を使う)
        |
        +--> #33166 (W8A8 act/weight scaling の丸め修正)

#31857 --> htp-trace.h --> #33741
#31954 --> iq2xxs-tables.h --> #33581
```

---

## §3 個別の実測記録

再現用スクリプト: `continuations/c74/p74_probe_pick.sh`（各 sha を clean tree から
cherry-pick -n し、衝突集合と conflict marker 数を記録してから `git reset --hard` で戻す）。

### §3.1 `ca123ba763` #33166 - defer

```
$ git cherry-pick -n ca123ba763
CONFLICT (content): Merge conflict in ggml/src/ggml-hexagon/ggml-hexagon.cpp
CONFLICT (modify/delete): ggml/src/ggml-hexagon/htp-kparams.cpp deleted in HEAD and modified ...
CONFLICT (modify/delete): ggml/src/ggml-hexagon/htp/hmx-fa-w8a8-kernels.h deleted in HEAD and modified ...
CONFLICT (modify/delete): ggml/src/ggml-hexagon/htp/hmx-int-utils.h deleted in HEAD and modified ...
CONFLICT (modify/delete): ggml/src/ggml-hexagon/htp/hmx-mm-kernels-tiled-int.h deleted in HEAD and modified ...
```

衝突 5 件（content 1、modify/delete 4）。

- content 衝突は `opt_*` 既定値宣言ブロックの並び差のみ（fork の
  `opt_iq2s_gather` / `opt_iq3xxs_gather` / `opt_iq3s_gather` と上流の power mode
  ヘルパ位置の差）。機序としては解ける。
- しかし payload の実体は `hmx-int-utils.h` と `hmx-mm-kernels-tiled-int.h` の
  丸め処理（`hmx_qf32_to_i32_zp128` 新設、`v_rnd` による round-to-nearest、
  `hvx_vec_i32_from_qf32_rnd` への置換）であり、**fork に呼び出し元が 0 件**。
- 解ける 2 ファイル（`hvx-base.h` のヘルパ追加、`ggml-hexagon.cpp` のコメント修正）
  だけを取り込むと、使用者のいない死んだヘルパが増えるだけで利益がない。

**採用しない。** 正確性修正の対象が fork に存在しないコードだから。

### §3.2 `fb8774a79f` #33741 - defer

```
CONFLICT (content): Merge conflict in ggml/src/ggml-hexagon/htp/flash-attn-ops.c   (29 markers)
CONFLICT (content): Merge conflict in ggml/src/ggml-hexagon/htp/flash-attn-ops.h   (4 markers)
CONFLICT (modify/delete): ggml/src/ggml-hexagon/htp/hmx-fa-w8a8-kernels.h
CONFLICT (modify/delete): ggml/src/ggml-hexagon/htp/matmul-hmx-f16.c
```

「fork の挙動を保ち上流の機構を取る」を最大限に解釈し、上流版 `flash-attn-ops.c/.h`
をそのまま置いて DSP をビルドした実測（`build/c74-base --target htp-v81`）:

```
flash-attn-ops.c:13:10: fatal error: 'htp-trace.h' file not found
1 error generated.
```

上流 `flash-attn-ops.c` の include のうち fork に無いもの:

| 欠落 include | 生成元 |
| --- | --- |
| `htp-trace.h` | #31857 |
| `hmx-fa-fp16-kernels.h` | #33347 |
| `hmx-fa-w8a8-kernels.h` | #32582 |

`flash-attn-ops.c` 側の差分は 2,227 行（fork のファイルは 2,743 行）で、実質的な書き換え。
fork 側は Phase 62 以降の B2 FA バッチ経路を持つため、上流版をそのまま採ると
fork の prefill ホットパスを未検証のまま差し替えることになる。

**採用しない。** 依存 3 件（#31857、#32582、#33347）のうち 2 件が対象外。

### §3.3 `bd9a15f6ad` #33581 - defer

```
CONFLICT (content): docs/backend/snapdragon/README.md            (2 markers)
CONFLICT (content): ggml/src/ggml-hexagon/ggml-hexagon.cpp       (1 marker)
CONFLICT (content): ggml/src/ggml-hexagon/htp/hvx-base.h         (1 marker)
CONFLICT (content): ggml/src/ggml-hexagon/htp/matmul-ops.c       (5 markers)
CONFLICT (content): scripts/snapdragon/run.py                    (1 marker)
CONFLICT (modify/delete): htp-kparams.cpp, hmx-fa-w8a8-kernels.h, hmx-mm-f16-kernels.h,
                          hmx-mm-w8a8-kernels.h, hmx-w8a8-utils.h, matmul-hmx-f16.c,
                          matmul-internal.h
```

衝突 12 件（content 5、modify/delete 7）。上流版 `matmul-ops.c` を置いたビルド:

```
matmul-ops.c:1:10: fatal error: 'matmul-internal.h' file not found
```

上流 `matmul-ops.c` の include のうち fork に無いもの: `matmul-internal.h`、
`matmul-hmx-w8a8.h`、`matmul-hmx-f16.h`、`matmul-hvx.h`（以上 #33347）、
`iq2xxs-tables.h`（#31954）。

fused GLU / rescale の最適化本体は `hmx-mm-w8a8-kernels.h` と `htp-kparams.cpp` にあり、
どちらも fork に存在しない。

**採用しない。** 前提が #33347 と #30843。

### §3.4 `c2d2fc6a10` #33347 - defer

```
40 パスが衝突（content 19、fork に存在しないファイル 21）
rename/delete 4 件:
  hmx-fa-kernels.h            -> hmx-fa-fp16-kernels.h
  hmx-mm-kernels-tiled-fp.h   -> hmx-mm-f16-kernels.h
  hmx-mm-kernels-tiled-int.h  -> hmx-mm-w8a8-kernels.h
  hmx-int-utils.h             -> hmx-w8a8-utils.h
content 衝突の大きいもの: matmul-ops.h 24, matmul-ops.c 16, ggml-hexagon.cpp 15,
                          unary-ops.c 7, flash-attn-ops.c 6, softmax-ops.c 6
```

rename 元の `hmx-mm-kernels-tiled-fp.h` / `-int.h` は #32582 が作ったファイルで fork に無い。
差分は 72 ファイル、+13,576 / -8,799 行で、Op Fusion 一式（`htp-fusion`、`htp-kparams`、
`htp-lower`、`htp-repack`）を前提にする。

**衝突リスクの実測**: 本コミットは `hvx-mm-kernels-tiled.h` も変更する（319 行）。
このファイルには fork の **22 コミット**が載っており（IQ2_S/IQ2_XS/IQ3_XXS/IQ3_S の
repack、VTCM gather、Phase 64 の dotprod tiled マイクロカーネル）、
`iq2-family-repack.h` / `iq3-xxs-repack.h` / `iq3-s-repack.h` の 313 テンソル対応の土台でもある。
#32582 を将来採る場合も、まずこの衝突の監査が要る。

#### FWHT-32 の中身（コードで確認した範囲）

- 有効化: `GGML_HEXAGON_MM_FWHT`（`run.py` では `--hex-mm-fwht`）、`opt_mm_fwht` 既定 0。
  kparams 側で `htp_mm_kernel_is_hmx_w8a8(kernel_type) && opt_mm_fwht != 0` のとき
  `HTP_MM_FLAG_FWHT` を立てる。
- 実体: W8A8 HMX matmul の K 方向に block-32 の Fast Walsh-Hadamard Transform を
  オンラインで掛ける。i16 バタフライ 5 段（`hmx_w8a8_fwht32_i16_butterfly_pair`、
  `hmx_w8a8_fwht8_i16_inplace`）、回転テーブル `hmx_w8a8_fwht32_rs_s8` /
  `_rs_xor` / `_rs_s12` 系、`hmx_w8a8_fwht32_s12_i16`、`hmx_w8a8_store_or_fwht32_pair`。
- 目的: 活性の外れ値を回転で平準化し、W8A8 の量子化スケールを改善する。docs の表でも
  `MMSEL=3, FWHT=1` が「活性外れ値のあるモデルでの精度向上」枠。
- **Bonsai Q2_0 exit-plan への示唆**: FWHT-32 は W8A8 matmul のスケール精度の話であり、
  Q2_0 / IQ2 / IQ3 の repack 経路には触れない。したがって Q2_0 exit-plan の直接の
  判断材料にはならない。判断材料になるのは repack 側（#30635、不採用クローズ）である。
  W8A8 prefill を採る判断をする場合に限り、#32582 が前提になる。

---

## §4 明示スキップ（指示どおり 1 行ずつ記録）

| 上流 sha | PR | スキップ理由 |
| --- | --- | --- |
| `92f76e5c56` | #33407 | IQ2_XXS grid gather 最適化。fork の decode は CPU 律速（MUL_MAT 93-96% が CPU GEMV）で、PR 自体が prefill は平坦と宣言。現プロファイルに効かない |
| `58bd04a058` | #33497 | F8_E4M3 INF scale fix。fp8 不使用 |
| `e339c7d31d` | #33565 | DSV4_HC_COMB。27B 不使用（DSV4 系は不採用クローズと同じ理由） |
| `9a811bab3c` | #32979 | conv2d_dw 系。27B 不使用 |
| `59b716523f` | #32982 | conv2d_dw 系。27B 不使用 |
| `72a780e6a6` | #32989 | conv2d_dw 系。27B 不使用 |
| `aa631e031e` | #33178 | FA bias API 変更。利益なし、統合摩擦のみ |
| `239242322d` | #32740 | FA bias API 変更。利益なし、統合摩擦のみ |
| `e0f884d405` | #32582 | ggml-hexagon 2.0。Op Fusion 不採用クローズと同じ土俵。再評価トリガー（IQ2/IQ3 tiled 対応）は不変 |

不採用クローズ 7 件（#30843 Op Fusion、#30635 repack rework、#30854 toolchain v85、SGN、
DSV4 PRE/POST、LIGHTNING_INDEXER、#31055）は変わらない。

---

## §5 ビルドゲート - PASS

§9.1 のレシピ（SDK 付属 CMake、`HEXAGON_SDK_ROOT`、`HEXAGON_TOOLS_ROOT`、
`PREBUILT_LIB_DIR=toolv19_v81`、`GGML_OPENMP=OFF`、
`GGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm`）を
`continuations/c74/p74_build.sh` に固定した。

```
SDKCMAKE=C:/Qualcomm/Hexagon_SDK/6.6.0.0/tools/cmake-3.28.3-windows-x86_64/bin/cmake.exe
TOOLS   =C:/Qualcomm/Hexagon_SDK/6.6.0.0/tools/HEXAGON_Tools/19.0.07
NDK     =D:/android-sdk/ndk/29.0.14206865
targets = ggml-cpu ggml-hexagon htp-v81
```

### §5.1 3 ターゲットのリンク結果

`BUILD_EXIT=0`、41/41 ステップ完了（`build/c74-base`）。

| 成果物 | sha256 | サイズ |
| --- | --- | --- |
| `bin/libggml-cpu.so` | `3827f43dcee3f68ee5dbe4b6d542e8c55da9423995041a15c91faec0c19ca234` | 6,296,352 |
| `bin/libggml-base.so` | `4b4a7535dbd78614aa80fe8ae8456863c4ce046c782732acfae3ba7decaf6f41` | 8,250,736 |
| `bin/libggml-hexagon.so` | `c4d45b08adc41ef9052344340b76dc09d4fdc4321892406a884002b6fec6fd71` | 7,897,040 |
| `ggml/src/ggml-hexagon/libggml-htp-v81.so` | `54438a86de432f36d3197dd01d3c5f07a0aab6010ef4e60592875d5d5cf866d7` | 1,060,904 |

**ビルドパス**: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c74/build/c74-base`
（`libggml-hexagon.so` の hash はビルドディレクトリのパスに依存する。標準 `8259e4b0`
のビルド資産は別ディレクトリなので上書きしていない。）

同じソースから再ビルドして上記 3 つの hash が一致した。cherry-pick 試行後に
ツリーが基準へ完全に戻っていることの確認を兼ねる。

### §5.2 dotprod ガードの作動証跡

Phase 64 の `p64_build_dotprod.ps1` と同じ 3 つの assert を
`continuations/c74/p74_dotprod_guard.sh` に移植し、両方向で確認した。

| ビルド | `GGML_CPU_ARM_ARCH`（CMakeCache 実測） | sdot 個数（objdump） | ガード |
| --- | --- | --- | --- |
| `build/c74-base`（本番） | `armv8.6-a+dotprod+i8mm` | **1,376** | `GUARD PASS`（exit 0） |
| `build/c74-neg`（負制御、`armv8`） | `armv8` | **0** | `FAIL: GGML_CPU_ARM_ARCH did not take`（exit 1） |

- sdot は `llvm-objdump -d --no-show-raw-insn` の `\bsdot\b` カウント。
  Phase 64 の期待値 1,376 と**完全一致**した。
- 負制御は dotprod 無しで実際にビルドして作った（推測ではない）。同じバイナリの
  sdot は 0 なので、ガードの 2 番目の assert（sdot 0 を拒否）も同時に成立している。
- したがって「dotprod-free ビルドを拒否する」機構は機能している。

---

## §6 重複・revert の確認

| 確認 | 結果 |
| --- | --- |
| 4 件の patch-id が fork ブランチ内（merge-base `d81235049` 以降 332 コミット）に存在するか | **0 件**（未取り込みであることの確認） |
| fork ブランチ内の revert コミット | **0 件** |
| fork ブランチ内で #33166 / #33741 / #33581 / #33347 / #32582 / #30843 に言及するコミット | **0 件** |
| 取り込み済み 25 件（Phase 62 の 14 + Phase 64 の 11）との重複 | なし。4 件はいずれも #32582 以降の層で、取り込み済み 25 件より上流 |
| FA 系の当たり（#30731 取り込み済みに対する #33741） | fork の FA は独自の B2 バッチ経路を持ち、上流 #33741 は #33347 のカーネル分割後の形。同一ファイル上で 29 箇所が衝突し、依存も解けないため defer |

`ggml/src/ggml-hexagon` 配下の fork コミットは 76 件。そのうち `hvx-mm-kernels-tiled.h`
には 22 件が載っている（§3.4）。

---

## §7 次フェーズへの引き継ぎ

1. **本ブランチは実機未検証。** hash ゲート（NGL=44 / NGL=0 の新基準）と品質ゲート
   （argmax 61/64 以上相当）を通すまで標準候補にしない。今回は取り込み 0 件なので、
   そもそも標準 `8259e4b0` に対する差分は報告書とスクリプトのみ。
2. **4 件の再評価トリガーは #32582（と #30843）。** このどちらかを採らない限り、
   #33166 / #33741 / #33581 / #33347 は原理的に動かない（§2 の依存マップ）。
   トリガー（IQ2/IQ3 tiled 対応）は不変。
3. **#32582 を採る場合の最初の関門は `hvx-mm-kernels-tiled.h`。** fork の 22 コミット
   （IQ2/IQ3 repack, VTCM gather, dotprod tiled）との衝突監査を先に行う。
   #33347 はこのファイルを 319 行変更する。
4. **#33741 は #31857（`htp-trace.h`）にも依存する。** #32582 だけを入れても解けない。
   `htp-trace.h` は #32582 と独立なので、単独で取り込める可能性がある（未試行）。
5. decode 関連（Phase 73 の iq2_xxs 裏取り、`MM_SELECT` 比較、server kill trap）は
   本フェーズで触れていない。別フェーズのまま。

---

## §8 成果物とコミット

| 種別 | パス |
| --- | --- |
| 報告書 | `iq2s-device-test/phase20-autonomous-correctness-memory/continuations/c74/phase74-report.md` |
| ビルドスクリプト（§9.1） | `.../c74/p74_build.sh` |
| dotprod ガード | `.../c74/p74_dotprod_guard.sh` |
| cherry-pick 実測スクリプト | `.../c74/p74_probe_pick.sh` |

コミット: `55bf17e13` から **1 コミット**（本報告書とスクリプト 3 本）。
コードの変更は 0 行（`ggml/` 配下に差分なし）。

`git diff 55bf17e13 --stat -- ggml/ src/` が空であることを push 前に確認する。
