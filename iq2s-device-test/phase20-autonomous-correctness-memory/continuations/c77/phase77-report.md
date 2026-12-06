# Phase 77 報告書: IQ2_S / IQ3_XXS の有効化と IQ3_S の切り分け

作業ブランチ `codex/c77-vtcm`（`codex/c76-3types` HEAD `3e3dd266d` から）。実機は NX741J、
全操作は `gate.sh with --project 27b` 経由。PR の投稿と `hexagon-iq2-tiled` の変更はしていない。

## 結論

1. **Phase 76 の「3型同時で 0x2e abort」は型のせいではなかった。** IQ2_S と IQ3_XXS は
   27B で一度も HTP に載っていない。型リストが2箇所に分かれており、Phase 76 は
   `htp-repack.h` の `htp_is_tiled_weight_type` だけを更新して、`htp-kparams.cpp` の
   `htp_matmul_check_types` を更新していなかった。`supports_op` は後者を通るので、
   新2型の重みは device バッファの試行に進まず CPU 側に落ちる。
2. **修正は 2 ファイル 6 行。** 27B の splits は **246 -> 141**。IQ2_S は 61 候補のうち 43、
   IQ3_XXS は 82 候補のうち 60 が HTP デバイスバッファに載り、HVX tiled kernel で実行される。
   TOKEN id は CPU 参照と一致（3404 / 3655 / 364 / 11）。
3. **abort は再現しない。** 修正前 1 run、修正後 3 run（うち2連続）すべて rc 0・exit 0。
   `0x2e` は `AEE_EINTERRUPTED`（46）で、VTCM 不足を表すコードではない。
4. **IQ3_S の k=0 は重み復号の誤りではない。** 均一データで 0.0000（期待 1.0）、
   ばらつきデータで NaN。書かれていないのではなく、誤った値が書かれている。
   他の 8191 要素は完全一致。型は無効のまま。
5. **MUL_MAT_ID は 27B に存在しない。** `_exps` テンソルも `MUL_MAT_ID` op も 0 件。
   Phase 76 の「expert 重みが MUL_MAT_ID 経由で CPU に落ちる」という見立ては、このモデルには
   当てはまらない。CPU に残るテンソルは HTP 側の静的バッファ上限によるもの。
6. 速度 A/B は所有者の判断待ちのため未実施。

---

## §1 0x2e の正体

`ggml-hexagon.cpp` の `dspqueue_read` は、返り値が `AEE_EEXPIRED` と `AEE_EWOULDBLOCK` 以外だと
`GGML_ABORT` する。今回の値 0x2e は SDK の `incs/stddef/AEEStdErr.h` で
`AEE_EINTERRUPTED`（46、waitable call is interrupted）に一致する。

つまり 0x2e は「DSP のセッションが落ちた後、ホスト側の待ちが中断された」という**結果**のコードで、
原因（VTCM 不足、descriptor 不正、DSP 例外）を直接は表さない。VTCM 合算説の根拠にはならない。

## §2 修正前の再現実験（p77r1）

c76 HEAD のまま（新2型は型リストから外れている）で、IQ2_S と IQ3_XXS を型リストに戻した
ホスト lib で 27B を回した。結果は完走（rc 0、splits 246、TOKEN id 4 値一致）で abort しない。

load ログを型別に集計すると、新2型のテンソルは `HTP0:0-HOST` か `CPU_Mapped` にあり、
`supports-op` はすべて `no`。`execute-op` に `iq2_s` / `iq3_xxs` は 1 件も出ない。

```
supports-op MUL_MAT|blk.2.ffn_gate.weight x  -> |5120:17408 x 5120:512 -> 17408:512|iq2_s x f32 -> f32|...|HTP0:0-HOST x NONE -> NONE|no
supports-op MUL_MAT|blk.63.ffn_gate.weight x  -> |...|q2_K x f32 -> f32|...|HTP0:0 x NONE -> NONE|yes
```

この時点で「3型を有効にすると abort」は成立しない。Phase 76 の abort run（splits 73）は
型の構成ではなく、HTP 側のメモリ状態が違う run だったと見るのが自然。

## §3 根本原因

`ggml/src/ggml-hexagon/htp-kparams.cpp` の `htp_matmul_check_types` は、MUL_MAT と MUL_MAT_ID の
それぞれで**型の許可リストを直書き**している。ここに IQ2_S / IQ3_XXS / IQ3_S が無い。
`htp_is_tiled_weight_type` とは別管理で、片方だけ更新しても動作は変わらない。

さらに `htp_matmul_is_hmx_eligible` は次の順で判定する。

- `htp_is_tiled_weight_type(wtype)` に含まれること
- `ggml_hexagon_tensor_will_tile(src0)` が真（重みが device バッファにあること）

kparams のリストに無い型は、最初の `supports_op` で `no` になり、重みは CPU 側のままなので
2つ目の条件も永久に満たさない。**型リストの追加だけでは、モデル実行では効かない。**

Phase 76 の「IQ2_S 単独 splits 246 = IQ2_XS 単独と同値」は、IQ2_S が何もしていないことの
裏付けだった。§6 で書いた「expert 重みが tensor 単位で CPU に落ちる」も、実際はこの型リスト漏れである。

## §4 修正

| ファイル | 変更 |
| --- | --- |
| `ggml/src/ggml-hexagon/htp-repack.h` | `htp_is_tiled_weight_type` に `GGML_TYPE_IQ2_S` と `GGML_TYPE_IQ3_XXS` |
| `ggml/src/ggml-hexagon/htp-kparams.cpp` | `htp_matmul_check_types` の 2 箇所（MUL_MAT_ID / MUL_MAT）に同じ2型 |

IQ3_S は両方のリストに入れていない（§6 の不具合が残るため）。

## §5 27B 測定

条件は Phase 76 と同じ（NGL 44、prompt 128 tokens、4 forwards、`p53_run.sh`）。同一セッションで
連続実行した run を区別して示す。swap は全 run で 1 GB を超えており、時間は比較に使わない。

| tag | 型構成 | 実行 | exit | splits | prefill | decode 4fwd | tokens | swap pages | mem0 KB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p77r1 | 修正前（新2型は未オフロード） | 単発 | 0 | 246 | 95,844 ms | 2,454 ms | 4 | 510,412 | 8,549,844 |
| p77r2 | 修正後 | 単発 verbose | 0 | **141** | 80,493 ms | 7,812 ms | 4 | 1,192,618 | 7,865,452 |
| p77r3a | 修正後 | 2連続 1本目 | 0 | **141** | 80,357 ms | 7,193 ms | 4 | 1,067,221 | 9,846,948 |
| p77r3b | 修正後 | 2連続 2本目 | 0 | **141** | 73,851 ms | 6,788 ms | 4 | 759,454 | 10,998,648 |
| p77final | 修正後（フック除去後の最終バイナリ） | 単発 | 0 | **141** | 71,051 ms | 2,359 ms | 4 | 680,613 | 10,256,764 |

TOKEN id は全 run で `3404 / 3655 / 364 / 11`。Phase 75 以降の CPU 参照値と一致する。

### 5.1 HTP 側の重み

`supports-op` の device バッファ試行を型別に集計（p77r2、テンソル数）。

| 型 | モデル内の候補 | device に載った | device 試行が no | device 試行なし |
| --- | --- | --- | --- | --- |
| iq2_xs | 46 | 26 | 0 | 20 |
| iq2_s | 61 | **43** | 0 | 18 |
| iq3_xxs | 82 | **60** | 12 | 10 |
| iq3_s | 64 | 0 | 53 | 11 |
| iq4_xs | 14 | 0 | 13 | 1 |
| iq1_m | 18 | 0 | 2 | 16 |
| iq1_s | 7 | 0 | 0 | 7 |

デバイスバッファは 4 本で、サイズは 1,065,021,440 / 1,042,878,464 / 1,039,421,440 / 932,270,080 B
（合計 3.80 GiB）。後半レイヤーのテンソルはここに入りきらず CPU 側に残る。

### 5.2 execute-op の型

修正前は `bf16` / `iq2_xxs` / `iq2_xs` だけ。修正後は `iq3_xxs` と `iq2_s` が加わる。
1 prefill あたりの dispatch 数は `iq3_xxs` 72 件、`iq2_s` 20 件（p77r2）。

### 5.3 最終バイナリ

フックを除去した最終 lib で probe / tbo / 27B を 1 ゲートで通した（`p77_final.sh`）。

- 恒等行列 probe: `iq2_s` 0/8192、`iq3_xxs` 0/8192（均一・ばらつきの 4 ケースとも 0）
- test-backend-ops: `iq2_s` 49 cases 0 fail（7 unsupported）、`iq3_xxs` 49 cases 0 fail（7）、
  `iq3_s` 56 cases すべて unsupported（型は無効のまま）
- 27B: rc 0、exit 0、splits 141、TOKEN id `3404 / 3655 / 364 / 11`
- 標準セット復元: skel `cdc628a9...` が元と一致、残留 `decode-probe` なし

## §6 IQ3_S の k=0

恒等行列 probe（32x256 の重み x 256x256 の単位行列）で、**全 32 行の n=0 だけが不一致**、
他 8191 要素は完全一致。Phase 76 の 32/8192 と一致する。

今回わかったこと。

1. 出力バッファを 12345 で埋めてから計算しても、n=0 の値は 12345 にならない。
   **書かれていないのではなく、誤った値が書かれている。**
2. 均一データ（全 index 0、sign 0、scale 0）では `0.0000`（期待 1.0）。
3. ばらつきデータでは `NaN` / `-NaN`。fp16 の NaN パターンを float として読んだ形。
4. 期待値は `d * (2*scale+1) * grid[idx][0]`。均一なら d=1.0、scale=0、grid=1 で 1.0。
   0.0000 は d をほぼ 0（fp16 の最小付近）として読んだ場合と一致し、NaN は同じ箇所が
   ランダムなバイト列だった場合と一致する。

以上から、**k=0 の d スライスが gather のスクラッチ領域（タイル先頭 + 512 B）を指している**と
見ている。Phase 76 に候補として挙げた「LUT サイズ（16,640 B）」「9 bit index の bit 10」
「gather 先頭ワード」は、k>=1 が完全一致であることから否定できる。

IQ3_S は `htp_is_tiled_weight_type` と `htp_matmul_check_types` の両方から外したままにした。
次フェーズは `IQ3S_D_OFF`（384）と `iq_load_d` のアドレス計算を、tile の padded と
スクラッチ位置（`htp_tensor_get_tile_padded_size - HTP_TENSOR_TILE_SCRATCH_IQ3`）の関係で追う。

## §7 MUL_MAT_ID と CPU 残留テンソル

- 27B の load ログに `_exps` テンソルは 0 件、`GGML_OP_MUL_MAT_ID` の execute-op も 0 件。
  このモデルは dense（attn + ssm のハイブリッド）で、MoE 経路を通らない。
- したがって Phase 76 の「expert 重みが MUL_MAT_ID 経由で tensor 単位に CPU へ落ちる」は
  このモデルの説明にならない。CPU に残る理由は §5.1 の device バッファ上限。
- `htp_matmul_check_types` の MUL_MAT_ID 分岐に IQ2_XS などが入っているのは事実で、MoE モデルなら
  経路は存在する。ただし今回の測定対象では効果が無い。

設計メモ（実装は次フェーズ以降、所有者判断）:

- MUL_MAT_ID の tiled 対応は、この 27B では**効果ゼロ**。MoE モデルを用意するまで着手しない。
- 着手する場合の当たり: (1) `htp_matmul_check_types` の MUL_MAT_ID 分岐に型を追加、
  (2) expert 重みを行 32 の倍数に揃えたタイルに載せる（現行 `htp_is_tiled_weight_tensor` は
  `ne[0] % 32` だけ見るので、2D の expert 行列はそのまま乗る）、
  (3) `ids` で行ブロックを選ぶ部分を tiled カーネルの `src0_row_start` に接続する。
- 工数感: 型の追加だけであれば 0.2 人日。ids 経路の接続と数値検証で 1.5-2 人日。

## §8 速度 A/B（未実施）

常駐アプリの停止が必要なため、所有者の判断を待って実施する。今回の run はすべて
swap-out が 1 GB を超えており、`p66_common.sh` の規約どおり比較に使わない。

## §9 次フェーズ

1. IQ3_S の d スライス（§6 の当たり）を直し、probe 0/8192 と tbo の通過を確認して有効化。
2. IQ3_XXS の device 試行が no になる 12 テンソルと、試行されない 10 テンソルの理由。
3. 速度 A/B（所有者承認後）。
4. `hexagon-iq2-tiled`（凍結中）への follow-up は、投稿後に別ブランチで cherry-pick。

## §10 安全確認

- 標準 4 lib（base `d950aa96` / cpu `abecaf60` / hexagon `c9dadbde` / skel `cdc628a9`）は
  各 run の前後で sha256 を検証。`p77_evid.sh` の `P77E_RESTORED` が元の skel と一致。
- ビルド lib は `build/c77` に隔離。メイン worktree の未コミット 9 ファイルは未変更。
- 各 run 後に `decode-probe` の残留プロセスが無いことを `P77E_STRAY` で確認。
