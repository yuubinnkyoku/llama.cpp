# Phase 86 (Upstream Lane): hexagon-iq-tiled の履歴整形 (amend + 再構成 + force-push)

作業日: 2026-12-15 23:13-23:55 (JST)。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-r84` (branch `codex/c86-reorder`)。
PC のみの作業。実機・モデル・adb・npu-gate には触れていない。メイン worktree (`codex/w5-quant`) も不使用。

## 0. 結論

- 判定: **PASS**。
- **新 tip = `9f1aa9c5b`** (`hexagon-iq-tiled` に force-push 済み)。旧 tip `bcea40de3` は `refs/deleted/hexagon-iq-tiled-bcea` に退避した。
- 最終 tree は `bcea40de3` と**バイト同一** (`git diff bcea40de3 9f1aa9c5b` が空)。Phase 84/85 の実機検証はそのまま有効で、実機の再実験は不要。
- 履歴は 6 コミットのまま: 1=融合ガード、2=IQ2_XS、3=IQ2_S、4=IQ3_XXS、5=IQ3_S、6=docs。base は `6790357d4`。
- 全 6 コミットで hexagon ターゲットのビルドが **rc=0**。最終 tip の sdot は **1,120** (r84/u84 と同値)。
- IQ2_XS のメッセージは (a)-(e) を実装で確認して書き直した。**草案の最終段落「fits htp_tiled_row_size() without a new case」は実装と逆**だった (このコミット自身が `htp_tiled_row_size()` に IQ2_XS の case を追加している) ので、事実に合わせて修正した (§2.2)。
- 融合コミットのメッセージから **`dspqueue_read 0x2e` を削除**した。0x2e は Phase 51 の DMA64 実験で観測された別件のコードで、混合ペア融合での観測記録はない。c82/c83/c84 の生ログはいずれも `dspqueue` 0 件だった。機序はコード上の説明 (src0 の LUT を 1 本だけ初期化し、2 つ目の重みを誤った grid で読む) に留めた (§3.2)。

## 1. 目標0: 事前確認と退避

| # | 確認 | 結果 |
| --- | --- | --- |
| 1 | `git fetch origin` 後の `origin/hexagon-iq-tiled` | `bcea40de3` (期待どおり) |
| 2 | 退避 ref | `git push origin bcea40de3:refs/deleted/hexagon-iq-tiled-bcea` -> `refs/deleted/hexagon-iq-tiled-bcea` = `bcea40de3` |
| 3 | `htp_mm_hmx_lut_bytes_raw` の 5 型 switch | `ggml/src/ggml-hexagon/htp/matmul-ops.h:417-426` |
| 4 | 定数の定義コミット (`git log -S`) | IQ2XS=`6b38d1cb2`、IQ2S=`3d60c0f4e`、IQ3XXS=`fc86b229d`、IQ3S=`01aac93d2`、IQ2XXS=`92f76e5c5` (base 以前) |
| 5 | base の `htp-tensor.h` | `HTP_IQ2XXS_GRID_OFF/REGION` のみ。4 型分は無い (grep `GRID_OFF` が 2 行 = 1 型分) |
| 6 | 融合コミットの差分 | `htp-fusion.cpp` +2/-2、`htp-kparams.cpp` +2/-2、`matmul-ops.h` +18/-6 |
| 7 | 作業場所 | `llama.cpp-r84` に `codex/c86-reorder` を `6790357d4` から作成 |

項目 5 が重要で、`htp_mm_hmx_lut_bytes_raw` は base では IQ2_XXS の定数しか参照できない。よってコミット 1 (ガード) は IQ2_XXS の case だけを持ち、残り 4 型の case は各型コミットが持ち込む構成にした。

## 2. 目標1: IQ2_XS コミットメッセージの修正

旧メッセージ (`6b38d1cb2`) の技術主張を実装で確認した。判定は (a)-(e)。

| # | 旧文言 | 実装の事実 | 判定 |
| --- | --- | --- | --- |
| (a) | gather the 4 magnitude bytes of each grid entry | IQ2_XS の grid entry は **2 B**。`HTP_IQ2XS_GRID_BYTES 1024` = 512 entries x 8 elements x 2-bit。カーネルは `Q6_vgather_ARMVh` (halfword gather) を 1 タイル 2 回 | **誤り。削除** (4 B は IQ3 系) |
| (b) | one vlut16 nibble table | `HTP_IQ2XS_NIBBLE_BYTES 128` = 16 entries x 4 B。`iq2xxs_decode_expand` が `Q6_Wh_vlut16_VbVhR(v_n, v_nib_lut, 0)` で使う | 正しい。**採用** (文言を共有関係が分かる形に) |
| (c) | replicated 8 times in VTCM to spread bank conflicts | `HTP_IQ2XS_GRID_COPIES 8`、`GRID_SKEW 4`、`GRID_STRIDE = GRID_BYTES + SKEW`。コピー c は `c * 1028` B に置かれ、lane h は copy `h & 7` を読む (`lane_off[h] = (h & 7) * GRID_STRIDE`) | 正しい。**採用** (「8 skewed copies」と正確化) |
| (d) | 10 bit index、low 8 bits を 1 バイト + 2 high bits を sign byte | IQ2_XS の qs 語は **9-bit grid index (bits 0..8) + 7-bit sign index (bits 9..15)** (`matmul-internal.h` のコメント、`IQ2XS_SIGN_SHIFT 9`、`IQ2XS_SIGN_MASK 0x7F`、`IQ2XS_IDX_LO_MASK/HI_MASK 0x3FE`)。旧文言は **IQ2_S の記述の混入** | **誤り。削除** |
| (e) | decode with the IQ2_XXS nibble table | タイルカーネルは `iq2xxs_decode_expand(v_c, v_sgn, v_w, &v_ls, iq2xs_vtcm_lut)` を呼ぶ。nibble 領域 128 B は `iq2xxs-tables.h` と**バイト一致** (先頭 128 B を機械比較) | 正しい。**採用** (共有ルーチンであることを明記) |

### 2.1 採用した新メッセージ (全文)

```
hexagon: add tiled matmul for IQ2_XS

Route IQ2_XS weights through the 2.0 tiled path: repack the blocks into
32x32 tiles and decode them on the HTP.

- 296 B tile: 256 B of qs words (a 9-bit grid index and a 7-bit sign
  index per 8 element group), 32 B of scale nibbles (two 4-bit scales
  per row) and 8 B of d.
- 512 entry grid LUT, 8 skewed copies in VTCM, two halfword gathers per
  tile. The nibble table and the IQ2_XXS expand routine are the shared
  ones.

The tile has the same size as the ggml blocks, so the IQ2_XS case in
htp_tiled_row_size() returns the ggml byte count and the in place repack
needs no extra buffer space.

Evidence on the device: identity probe 0/8192, test-backend-ops MUL_MAT
46/46.

Assisted-by: Mistral Vibe
```

確認の根拠:

- 296 B = 256 B qs + 32 B scales + 8 B d: `htp-tensor.h:37`、docs `developer.md` の `bytes 0..255` / `256..263` / `264..295`、`htp-repack.cpp:1552-1567` (`IQ2_XS_QS_PL_BYTES 256`、`IQ2_XS_D_OFF 256`、`IQ2_XS_SCALE_OFF 264`)。
- 「per 8 element group」は ggml の `block_iq2_xs` に合わせた。`dequantize_row_iq2_xs` は 1 halfword (`qs[4*ib32 + l]`) から 8 要素を出し、`& 511` が 9-bit index、`>> 9` が 7-bit sign である。
- 「two 4-bit scales per row」は `iq_load_nibble_scales` (低 nibble = k 0..15、高 nibble = k 16..31) と docs の `264 + r` 行で一致。
- 「two halfword gathers per tile」は `iq2xs_gather_issue` の `Q6_vgather_ARMVh` 2 回 (groups 0,1 と 2,3)。

### 2.2 草案から変えた 1 点 (実装と逆だった箇所)

指示の草案は最終段落を「The tile has the same size as the ggml blocks, so the in place repack fits htp_tiled_row_size() without a new case.」としていたが、**このコミットは `htp_tiled_row_size()` に IQ2_XS の case を追加している** (`htp-repack.h` の差分 +4 行、`if (type == GGML_TYPE_IQ2_XS) return (ne0 / 256) * (HTP_TENSOR_TILE_SIZE_IQ2_XS / 4);`)。旧メッセージの同じ主張も誤りである。サイズが ggml ブロックと同じ (296/4 = 74 = `ggml_row_size` の 74 B / 256 要素) ことは事実なので、その事実だけを残し、case があることを正しく書いた。

## 3. 目標2: 履歴の再構成

### 3.1 新旧 sha 対応

| 新 # | 新 sha | 内容 | 旧 # | 旧 sha |
| ---: | --- | --- | ---: | --- |
| 1 | `9c1fdc004` | 混合型融合チェックを raw LUT サイズ比較へ | 6 | `bcea40de3` |
| 2 | `44607aeb6` | IQ2_XS | 1 | `6b38d1cb2` |
| 3 | `1413e2b47` | IQ2_S | 2 | `3d60c0f4e` |
| 4 | `67231ff7b` | IQ3_XXS | 3 | `fc86b229d` |
| 5 | `359c6a4fa` | IQ3_S | 4 | `01aac93d2` |
| 6 | `9f1aa9c5b` | docs | 5 | `b1e9a5a3a` |

### 3.2 コミット 1 (融合ガード) のメッセージ全文

```
hexagon: compare raw LUT sizes in mixed-type fusion check

The check compared htp_mm_hmx_lut_bytes, which rounds the LUT payload of
each type up to the 2048-byte tile. Two grid types whose payloads land in
the same 2048-byte bucket therefore pass the check, and the fused node
initializes one LUT from src0 only, so the second weight decodes through
the wrong grid.

Compare the payload size before the tile rounding instead
(htp_mm_hmx_lut_bytes_raw). Types without a LUT still compare as 0 on both
sides, so their mixed support is unchanged. On master only IQ2_XXS carries
a LUT, so this changes nothing there; the tiled grid types added by the
following commits register their raw sizes in the same function, and their
mixed pairs are rejected on sight.

Assisted-by: Mistral Vibe
```

旧メッセージからの変更点:

- 「IQ2_S (16672 B) と IQ3_S (16544 B) が 18432 に丸まる」の具体例を、型に依存しない「同じ 2048 B バケット」の説明に一般化した。先頭に来るコミットでは 4 型の定数がまだ無いため。
- **「which faults the DSP (dspqueue_read 0x2e)」を削除**。0x2e (AEE_EBADPARM 相当) は Phase 51 の DMA64 実験で観測された別件で、混合ペア融合での観測記録は無い。c82 (`probe_fused` の 15 ペア) / c83 / c84 の生ログはいずれも `dspqueue` / `Aborted` / `0x2e` が 0 件。Phase 85 では、素の master で IQ2_XS+IQ3_XXS の 3 層がそもそも融合しないことも確認済み。コード上の機序 (LUT は src0 から 1 本だけ初期化され、2 つ目の重みは誤った grid で復号される) だけを残した。
- 「The five IQ types now all differ, so no mixed IQ group forms. This also refuses IQ2_XXS+IQ2_XS, IQ2_XXS+IQ3_XXS and IQ2_XS+IQ3_XXS」も、コミット 1 の時点では 4 型の定数が無く成立しない記述なので、「following commits が同じ関数に raw サイズを登録する」という形に書き換えた。

### 3.3 再構成の方法 (case の分配)

1. `git switch -c codex/c86-reorder 6790357d4`
2. `git cherry-pick -n bcea40de3` -> `matmul-ops.h` だけ衝突。`htp_mm_hmx_lut_bytes_raw` の case を **IQ2_XXS と default のみ**に解決してコミット。
3. `6b38d1cb2` -> `3d60c0f4e` -> `fc86b229d` -> `01aac93d2` を順に `cherry-pick -n`。各回で `matmul-ops.h` が衝突する (旧履歴は型コミットが **tile 丸め後の** `htp_mm_hmx_lut_bytes` に case を足す形だったため) ので、旧コミットのファイルを土台に `htp_mm_hmx_lut_bytes_raw` + 新しい `htp_mm_hmx_lut_bytes` ラッパを書き、**自型の case を 1 行だけ**足した。メッセージは旧型コミットのまま (IQ2_XS のみ §2.1)。
4. `b1e9a5a3a` (docs) は衝突なしで適用できた。

各コミットの raw case 数 (grep `case HTP_TYPE_IQ[23]` の本数、既存の 1 件を含む): 2, 3, 4, 5, 6, 6。型コミットごとに 1 行ずつ増えている。
各コミットの `htp-tensor.h` の `GRID_OFF` 出現数 (1 型 2 行): 2, 4, 6, 8, 10, 10。コミット 1 では IQ2_XXS のみである。

### 3.4 tree 同一性 (最重要ゲート)

```
$ git diff --stat bcea40de3 9f1aa9c5b
(出力なし)
$ echo $?
0
```

`git diff bcea40de3 codex/c86-reorder` が空であることを確認した。したがって lib の生成物も同一条件で作られ、Phase 84/85 の実機結果 (tbo 6 型、恒等 probe、融合ペア行列、27B の splits 52 / TOKEN 3404 3655 364 11) はそのまま有効。

### 3.5 range-diff (全文)

```
6:  bcea40de3 ! 1:  9c1fdc004 hexagon: compare raw LUT sizes in mixed-type fusion check
    @@ Metadata
      ## Commit message ##
         hexagon: compare raw LUT sizes in mixed-type fusion check
     
    -    The check compared htp_mm_hmx_lut_bytes, which rounds the LUT payload of each
    -    type up to the 2048-byte tile. IQ2_S (16672 B) and IQ3_S (16544 B) both round
    -    to 18432, so the check allowed a mixed group. The HTP side then built the VTCM
    -    grid LUT from src0 only, and the IQ3_S weight decoded through the IQ2_S table,
    -    which faults the DSP (dspqueue_read 0x2e).
    +    The check compared htp_mm_hmx_lut_bytes, which rounds the LUT payload of
    +    each type up to the 2048-byte tile. Two grid types whose payloads land in
    +    the same 2048-byte bucket therefore pass the check, and the fused node
    +    initializes one LUT from src0 only, so the second weight decodes through
    +    the wrong grid.
     
    -    Compare the payload size before the tile rounding instead. The five IQ types
    -    now all differ, so no mixed IQ group forms. This also refuses IQ2_XXS+IQ2_XS,
    -    IQ2_XXS+IQ3_XXS and IQ2_XS+IQ3_XXS, which the old check allowed. That is the
    -    safe side: a refused fusion only costs speed. Types without a LUT still
    -    compare as 0 on both sides, so their mixed support is unchanged.
    +    Compare the payload size before the tile rounding instead
    +    (htp_mm_hmx_lut_bytes_raw). Types without a LUT still compare as 0 on both
    +    sides, so their mixed support is unchanged. On master only IQ2_XXS carries
    +    a LUT, so this changes nothing there; the tiled grid types added by the
    +    following commits register their raw sizes in the same function, and their
    +    mixed pairs are rejected on sight.
     
         Assisted-by: Mistral Vibe
     
    @@ ggml/src/ggml-hexagon/htp/matmul-ops.h: static inline void htp_mm_hmx_get_batche
          *size_per_mn_out = sizeof(uint16_t);
      }
      
    --static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
     +// LUT payload size before tile alignment. The payload holds the grid table of one type only.
     +static inline size_t htp_mm_hmx_lut_bytes_raw(int wtype) {
    -     switch (wtype) {
    --        case HTP_TYPE_IQ2_XXS: return hex_align_up(HTP_IQ2XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    --        case HTP_TYPE_IQ2_XS:  return hex_align_up(HTP_IQ2XS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    --        case HTP_TYPE_IQ2_S:   return hex_align_up(HTP_IQ2S_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    --        case HTP_TYPE_IQ3_XXS: return hex_align_up(HTP_IQ3XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    --        case HTP_TYPE_IQ3_S:   return hex_align_up(HTP_IQ3S_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    ++    switch (wtype) {
     +        case HTP_TYPE_IQ2_XXS: return HTP_IQ2XXS_GRID_OFF + HTP_IQ2XXS_GRID_REGION;
    -+        case HTP_TYPE_IQ2_XS:  return HTP_IQ2XS_GRID_OFF  + HTP_IQ2XS_GRID_REGION;
    -+        case HTP_TYPE_IQ2_S:   return HTP_IQ2S_GRID_OFF   + HTP_IQ2S_GRID_REGION;
    -+        case HTP_TYPE_IQ3_XXS: return HTP_IQ3XXS_GRID_OFF + HTP_IQ3XXS_GRID_REGION;
    -+        case HTP_TYPE_IQ3_S:   return HTP_IQ3S_GRID_OFF   + HTP_IQ3S_GRID_REGION;
    -         default:               return 0;
    -     }
    - }
    - 
    -+// Tile-aligned LUT size, used to lay out VTCM. The tile rounding hides the payload differences between types, so the fusion checks use htp_mm_hmx_lut_bytes_raw instead.
    -+static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
    -+    return hex_align_up(htp_mm_hmx_lut_bytes_raw(wtype), HTP_MM_HMX_TILE_SIZE);
    ++        default:               return 0;
    ++    }
     +}
     +
    ++// Tile-aligned LUT size, used to lay out VTCM. The tile rounding hides the payload differences between types, so the fusion checks use htp_mm_hmx_lut_bytes_raw instead.
    + static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
    +-    return (wtype == HTP_TYPE_IQ2_XXS) ? hex_align_up(HTP_IQ2XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE) : 0;
    ++    return hex_align_up(htp_mm_hmx_lut_bytes_raw(wtype), HTP_MM_HMX_TILE_SIZE);
    + }
    + 
      static inline size_t htp_mm_hmx_get_2d_overhead(int wtype, bool pipeline, bool is_matmul_id) {
    -     size_t num_regions = pipeline ? 8 : (is_matmul_id ? 4 : 6);
    -     return num_regions * HTP_MM_HMX_TILE_SIZE + 256 + htp_mm_hmx_lut_bytes(wtype);
1:  6b38d1cb2 ! 2:  44607aeb6 hexagon: add tiled matmul for IQ2_XS
    @@ Commit message
         hexagon: add tiled matmul for IQ2_XS
     
         Route IQ2_XS weights through the 2.0 tiled path: repack the blocks into
    -    32x32 tiles, gather the 4 magnitude bytes of each grid entry, and decode
    -    with the IQ2_XXS nibble table.
    +    32x32 tiles and decode them on the HTP.
     
    -    - 296 B tile: 256 B of index bytes, 32 B of scale nibbles and 8 B of d.
    -    - A 512 entry grid LUT, replicated 8 times in VTCM to spread bank
    -      conflicts, and one vlut16 nibble table.
    -    - The tile keeps the low 8 bits of each 10 bit index as one byte and the
    -      2 high bits with the sign byte, so the IQ2_XXS gather works as is.
    +    - 296 B tile: 256 B of qs words (a 9-bit grid index and a 7-bit sign
    +      index per 8 element group), 32 B of scale nibbles (two 4-bit scales
    +      per row) and 8 B of d.
    +    - 512 entry grid LUT, 8 skewed copies in VTCM, two halfword gathers per
    +      tile. The nibble table and the IQ2_XXS expand routine are the shared
    +      ones.
     
    -    The tile has the same size as the ggml blocks, so the in place repack
    -    fits htp_tiled_row_size() without a new case.
    +    The tile has the same size as the ggml blocks, so the IQ2_XS case in
    +    htp_tiled_row_size() returns the ggml byte count and the in place repack
    +    needs no extra buffer space.
     
         Evidence on the device: identity probe 0/8192, test-backend-ops MUL_MAT
         46/46.
    @@ ggml/src/ggml-hexagon/htp/matmul-ops.c: void iq2xxs_lut_copy(uint8_t * restrict
     
      ## ggml/src/ggml-hexagon/htp/matmul-ops.h ##
     @@ ggml/src/ggml-hexagon/htp/matmul-ops.h: static inline void htp_mm_hmx_get_batched_chunk_costs(
    + static inline size_t htp_mm_hmx_lut_bytes_raw(int wtype) {
    +     switch (wtype) {
    +         case HTP_TYPE_IQ2_XXS: return HTP_IQ2XXS_GRID_OFF + HTP_IQ2XXS_GRID_REGION;
    ++        case HTP_TYPE_IQ2_XS:  return HTP_IQ2XS_GRID_OFF  + HTP_IQ2XS_GRID_REGION;
    +         default:               return 0;
    +     }
      }
    - 
    - static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
    -+    if (wtype == HTP_TYPE_IQ2_XS) {
    -+        return hex_align_up(HTP_IQ2XS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -+    }
    -     return (wtype == HTP_TYPE_IQ2_XXS) ? hex_align_up(HTP_IQ2XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE) : 0;
    - }
    - 
     @@ ggml/src/ggml-hexagon/htp/matmul-ops.h: struct htp_mm_hmx_vtcm_layout {
          size_t off_bias;          // bias in VTCM
          size_t off_scale;         // weight scale in VTCM
2:  3d60c0f4e ! 3:  1413e2b47 hexagon: add tiled matmul for IQ2_S
    @@ ggml/src/ggml-hexagon/htp/matmul-ops.c: void iq2xs_lut_copy(uint8_t * restrict l
      static __attribute__((noinline)) void hvx_rms_norm_mul_rows_f32(
     
      ## ggml/src/ggml-hexagon/htp/matmul-ops.h ##
    -@@ ggml/src/ggml-hexagon/htp/matmul-ops.h: static inline void htp_mm_hmx_get_batched_chunk_costs(
    - }
    - 
    - static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
    --    if (wtype == HTP_TYPE_IQ2_XS) {
    --        return hex_align_up(HTP_IQ2XS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -+    switch (wtype) {
    -+        case HTP_TYPE_IQ2_XXS: return hex_align_up(HTP_IQ2XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -+        case HTP_TYPE_IQ2_XS:  return hex_align_up(HTP_IQ2XS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -+        case HTP_TYPE_IQ2_S:   return hex_align_up(HTP_IQ2S_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -+        default:               return 0;
    +@@ ggml/src/ggml-hexagon/htp/matmul-ops.h: static inline size_t htp_mm_hmx_lut_bytes_raw(int wtype) {
    +     switch (wtype) {
    +         case HTP_TYPE_IQ2_XXS: return HTP_IQ2XXS_GRID_OFF + HTP_IQ2XXS_GRID_REGION;
    +         case HTP_TYPE_IQ2_XS:  return HTP_IQ2XS_GRID_OFF  + HTP_IQ2XS_GRID_REGION;
    ++        case HTP_TYPE_IQ2_S:   return HTP_IQ2S_GRID_OFF   + HTP_IQ2S_GRID_REGION;
    +         default:               return 0;
          }
    --    return (wtype == HTP_TYPE_IQ2_XXS) ? hex_align_up(HTP_IQ2XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE) : 0;
      }
    - 
    - static inline size_t htp_mm_hmx_get_2d_overhead(int wtype, bool pipeline, bool is_matmul_id) {
     @@ ggml/src/ggml-hexagon/htp/matmul-ops.h: static inline void htp_mm_hvx_vtcm_layout_build_ex(
          size_t dst_sz     = 0;
          size_t act_raw_sz = 0;
3:  fc86b229d ! 4:  67231ff7b hexagon: add tiled matmul for IQ3_XXS
    @@ ggml/src/ggml-hexagon/htp/matmul-ops.c: void iq2s_lut_copy(uint8_t * restrict lu
      // skewed copies of the 512-entry grid
     
      ## ggml/src/ggml-hexagon/htp/matmul-ops.h ##
    -@@ ggml/src/ggml-hexagon/htp/matmul-ops.h: static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
    -         case HTP_TYPE_IQ2_XXS: return hex_align_up(HTP_IQ2XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -         case HTP_TYPE_IQ2_XS:  return hex_align_up(HTP_IQ2XS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -         case HTP_TYPE_IQ2_S:   return hex_align_up(HTP_IQ2S_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -+        case HTP_TYPE_IQ3_XXS: return hex_align_up(HTP_IQ3XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    +@@ ggml/src/ggml-hexagon/htp/matmul-ops.h: static inline size_t htp_mm_hmx_lut_bytes_raw(int wtype) {
    +         case HTP_TYPE_IQ2_XXS: return HTP_IQ2XXS_GRID_OFF + HTP_IQ2XXS_GRID_REGION;
    +         case HTP_TYPE_IQ2_XS:  return HTP_IQ2XS_GRID_OFF  + HTP_IQ2XS_GRID_REGION;
    +         case HTP_TYPE_IQ2_S:   return HTP_IQ2S_GRID_OFF   + HTP_IQ2S_GRID_REGION;
    ++        case HTP_TYPE_IQ3_XXS: return HTP_IQ3XXS_GRID_OFF + HTP_IQ3XXS_GRID_REGION;
              default:               return 0;
          }
      }
4:  01aac93d2 ! 5:  359c6a4fa hexagon: add tiled matmul for IQ3_S
    @@ ggml/src/ggml-hexagon/htp/matmul-ops.c: void iq3xxs_grid_copy(uint8_t * restrict
      
     
      ## ggml/src/ggml-hexagon/htp/matmul-ops.h ##
    -@@ ggml/src/ggml-hexagon/htp/matmul-ops.h: static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
    -         case HTP_TYPE_IQ2_XS:  return hex_align_up(HTP_IQ2XS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -         case HTP_TYPE_IQ2_S:   return hex_align_up(HTP_IQ2S_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -         case HTP_TYPE_IQ3_XXS: return hex_align_up(HTP_IQ3XXS_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    -+        case HTP_TYPE_IQ3_S:   return hex_align_up(HTP_IQ3S_LUT_BYTES, HTP_MM_HMX_TILE_SIZE);
    +@@ ggml/src/ggml-hexagon/htp/matmul-ops.h: static inline size_t htp_mm_hmx_lut_bytes_raw(int wtype) {
    +         case HTP_TYPE_IQ2_XS:  return HTP_IQ2XS_GRID_OFF  + HTP_IQ2XS_GRID_REGION;
    +         case HTP_TYPE_IQ2_S:   return HTP_IQ2S_GRID_OFF   + HTP_IQ2S_GRID_REGION;
    +         case HTP_TYPE_IQ3_XXS: return HTP_IQ3XXS_GRID_OFF + HTP_IQ3XXS_GRID_REGION;
    ++        case HTP_TYPE_IQ3_S:   return HTP_IQ3S_GRID_OFF   + HTP_IQ3S_GRID_REGION;
              default:               return 0;
          }
      }
5:  b1e9a5a3a = 6:  9f1aa9c5b hexagon: document the IQ2/IQ3 tiled weight layouts
```

（元コマンド: `git range-diff 6790357d4..bcea40de3 6790357d4..codex/c86-reorder`。187 行。）

期待どおり: 旧 6 番 (融合) が新 1 番に移り、内容は 4 型 case を除いた形に縮小。型コミット 4 本は raw case 1 行の追加だけが差分。docs は `=` (完全一致)。

### 3.6 ビルド (全 6 コミット)

レシピは Phase 62 §9.1 (SDK 付属 CMake、NDK 29、`PREBUILT_LIB_DIR=toolv19_v81`、`-march=armv8.6-a+dotprod+i8mm`)。ビルド dir は `llama.cpp-r84/build/r84` を再利用した。

```
ninja -C build/r84 bin/libggml-hexagon.so ggml/src/ggml-hexagon/htp-v81
```

| 新 # | sha | 内容 | rc | 末尾 |
| ---: | --- | --- | ---: | --- |
| 1 | `9c1fdc004` | 融合ガード (base 直後) | 0 | `[44/44] Linking C shared library libggml-htp-v81.so` -> `[10/10] Completed 'htp-v81'` |
| 2 | `44607aeb6` | IQ2_XS | 0 | `[10/10] Completed 'htp-v81'` |
| 3 | `1413e2b47` | IQ2_S | 0 | `[10/10] Completed 'htp-v81'` |
| 4 | `67231ff7b` | IQ3_XXS | 0 | `[10/10] Completed 'htp-v81'` |
| 5 | `359c6a4fa` | IQ3_S | 0 | `[3/3] Completed 'htp-v81'` |
| 6 | `9f1aa9c5b` | docs (tip) | 0 | `[44/44] Linking C shared library libggml-htp-v81.so` -> `[10/10] Completed 'htp-v81'` |

全 6 コミットで実施した (必須の「コミット 1 と最終 tip」+ 推奨の「中間 2-5」)。生ログは PC の `/tmp/p86_build_<sha>.log` (揮発)。

### 3.7 sdot ガード (最終 tip)

```
cache: GGML_CPU_ARM_ARCH:STRING=armv8.6-a+dotprod+i8mm
sdot:  1120
```

Phase 84/85 と同じ **1,120**。tree が `bcea40de3` と同一なので期待どおり。指示書の 1,124 は旧 base (`a9d9b7e28`) の値。

## 4. 目標4: force-push と状態

```
$ git push --force-with-lease=refs/heads/hexagon-iq-tiled:bcea40de3 \
      origin codex/c86-reorder:refs/heads/hexagon-iq-tiled
 + bcea40de3...9f1aa9c5b codex/c86-reorder -> hexagon-iq-tiled (forced update)

$ git ls-remote origin refs/heads/hexagon-iq-tiled
9f1aa9c5b9cb021cd5fb7c337211192926019a57
```

- force-push は 1 回のみ。lease は `bcea40de3` を明示した。
- 退避: `refs/deleted/hexagon-iq-tiled-bcea` = `bcea40de3` (push 済み、削除していない)。
- `codex/c84-rebase2` は `904368868` のまま (無変更)。
- 本報告書は `codex/c86-reorder` に docs コミットとして積み、通常 push する。**`hexagon-iq-tiled` には載せない** (tip は `9f1aa9c5b` のまま)。
- **PR 投稿はしていない**。所有者が手動で行う。

## 5. スコープ外・注意

- 実機・モデル・adb・npu-gate・他プロジェクトのロックには触れていない。ビルドのみ PC。
- IQ2_S / IQ3_XXS / IQ3_S / docs のメッセージは変えていない (Phase 79 時点の記録として正しい)。
- コードの機能変更・docs の追記はしていない。tree は `bcea40de3` と同一。
- 所有者向けの残作業: PR 本文 Canvas のチェックリストにある sha を **`bcea40de3` -> `9f1aa9c5b`** に差し替える (Phase 85 の本文差し替え案と併せて)。
