# iLLaDA-8B x Hexagon W8.2: IQ3_S 減速機序の判別

実施: DSH / 検証・判定: Vibe
実施日: 2026-12-25 (JST)
ブランチ: `codex/llada-w0-arch` / 開始 HEAD: `2aa722eb2f6ed3ca8e36203771267156fa25a81a`

## 0. 結論

- 本Wは**PC側の既存データ読み取りのみ**。実機操作、adb、gate、clock読み取り、GUI、速度再測定、新規量子化はしていない。変更は `llada-htp/phase08-diag/` への追加のみ。
- **判定は候補B（実行時デコード計算律速）**。主軸のTask Bで、225 MUL_MAT重みの repack後bytes比は **IQ3_S / IQ4_XS = 3,688,103,936 / 4,551,081,984 = 0.81038**。事前凍結の **比 <= 1.2** に該当し、バイト比は名目比0.825にほぼ等しく、時間比2.817にも2.0にも達しない。
- 内訳: IQ3_Sの repack は **w8a8等への展開ではない**。456 B/tile は「256 B grid indices (qs) + 128 B signs + 32 B qh index high bits + 32 B scales + 8 B FP16 d」のまま。IQ4_XSも 576 B/tile = 512 Bの4-bit nibble indices + 64 BのFP16 scaleで、int8展開はない。
- 1 tileは **32 rows (ne1) x 32 k-elements (ne0) = 1,024要素**。全225重みの repack後総bytesは IQ3_S 3.688 GB、IQ4_XS 4.551 GB。ネイティブ比は IQ3_S **x1.0424**、IQ4_XS **x1.0617** で、どちらも名目近く、2倍級の膨張はない。
- **Task A**もBを支持: 4-run交互ペアの steady MemAvailable から求めたrun中消費の差 (IQ3_S - IQ4_XS) は pair1 **-0.4906 GB**、pair2 **-0.6627 GB**、平均 **-0.5766 GB**。名目all-tensor差 **-0.7487 GB** に近い負値で、候補A側の **+1.5 GB以上** には該当しない（両pairとも負、同方向）。ただし名目との差は +0.1720 GB、コード計算の repack差 -0.8630 GBとの差は +0.2863 GBあり、厳密なbyte一致ではない。この残差は未帰属のまま記録する。
- したがって失敗の引き継ぎは **「IQ3系デコードカーネルのコスト」**。repack形式の見直しを主レバーにする根拠にはならない。帯域律速のまま実転送が10GB級に増えているという候補Aは、静的byte計算でもメモリ実測でも支持されない。
- これは凍結基準と既存データからの判定であり、命令数・LUT参照回数・PVS/BVS stall等の直接カウンタ計測ではない。実カーネルのサイクル内訳は未取得であり、今後のhexagon-llamacpp側の作業範囲である。

## 1. Task A: mem TSV の run前 -> steady 消費量

### 方法（事後解析・新規測定なし）

対象は採用run5の4本の `*_clock_mem.tsv`（1秒ねらいのMemAvailable系列）。各runの `SAMPLER_START tag=... uptime_s=...` を起点に、`diffusion step: 0/160` から `diffusion step: 95/160` まで（最終step + 0.1 sの余裕）を **load+repack完了後の生成中** とし、その区間のMemAvailableの**中央値**を steady 値とした。

- `run前値` は TSV先頭サンプル（SAMPLER_STARTと同時刻の最初のサンプル）。`metrics.txt` の `mem_before_kb` との差は 1,480-5,676 kB と小さく、同じ傾向だった。
- `run中消費 = run前値 - steady中央値`（kB -> x1024 B -> decimal GB 10^9）。activeサンプル数は 33 / 16 / 13 / 34。
- `観測最小値` からのピーク消費（run前 - 全サンプル最小）も参考記録したが、**判定にはsteadyのみ使用**。1秒サンプルは repack/load の瞬間を捉えないことがある。
- pair中は IQ3_S の `/tmp` tmpfs 3.55GBが両腕に存在する。したがって絶対値ではなく、各run自身の前後差のみを比較した。

### 実測

| pair | 順序 | run | run前 kB | steady n | steady中央値 kB | run中消費 GB | 参考: 観測ピーク消費 GB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | IQ3_S -> IQ4_XS | IQ3_S | 6,705,996 | 33 | 2,214,016 | **4.5998** | 4.6697 |
| 1 | IQ3_S -> IQ4_XS | IQ4_XS | 6,703,972 | 16 | 1,732,892 | **5.0904** | 5.3703 |
| 2 | IQ4_XS -> IQ3_S | IQ4_XS | 6,997,404 | 13 | 2,039,616 | **5.0768** | 5.5452 |
| 2 | IQ4_XS -> IQ3_S | IQ3_S | 7,230,856 | 34 | 2,920,216 | **4.4141** | 4.6145 |

- pair1: IQ3_S - IQ4_XS = **-0.4906 GB**（名目all-tensor差 -0.7487 GBとの差 +0.2581 GB）
- pair2: IQ3_S - IQ4_XS = **-0.6627 GB**（名目差との差 +0.0860 GB）
- 2pair平均 = **-0.5766 GB**。名目差（3,539,075,072 - 4,287,758,336 = -748,683,264 B = **-0.7487 GB**）との差は **+0.1720 GB**。
- コード静的計算の repack後総bytes差 3,688,103,936 - 4,551,081,984 = **-0.8630 GB** との差は **+0.2863 GB**。
- 候補Aの目安 **+1.5 GB以上** は pair1/pair2 のどちらでも成立しない（実測は両方負）。pair間の食い違いもない。
- 参考: 観測ピーク消費（全系列の最小MemAvailableを使用）での差は pair1 -0.7006 GB、pair2 -0.9307 GB、平均 -0.8157 GB。名目差にさらに近いが、1秒サンプリングの取りこぼしとload過渡を含むため、**判定には使わない**。

### Task Aの評価

**B寄り**。2pairとも「IQ3_Sの方がIQ4_XSより消費が少ない」という名目方向で、+1.5GBの増大はどこにもない。一方で平均-0.577GBは名目-0.749GBより0.172GB浅く、正確なbyte会計ではない。MemAvailableはシステム全体の値で、モデル重み以外のバッファ、解放、swap等を含むため、この残差を追加の仮定なしに特定のバッファへ帰属させない。**Signedな方向と大きさはBと整合、Aは不支持**、これがTask Aの結論である。

## 2. Task B: repackタイル形式と repack後総bytes

### タイル形式（読み取りのみ）

**IQ3_S** (`htp-repack.cpp:1673-1697`, `htp-repack.h:53-56`, `htp-tensor.h:61`):

- `HTP_TENSOR_TILE_SIZE_IQ3_S = 456`。
- 内訳: `qs` 256 B + `signs` 128 B + `d` 8 B (4 x FP16) + `qh` 32 B + `scales` 32 B = **456 B**。実装上のオフセットは `qs:0`, `signs:256`, `d:384`, `qh:392`, `scales:424`。
- `qs` は `b->qs[8*kt_local+j]` をそのまま `tile[32*j+row]` へコピーし、`signs` を `memcpy`、`qh` を1 byte/rowそのままコピーする。`scales` は4-bitのscale byteをnibbleから取り出すだけ、`d` は元のFP16。**int8/floatへのdequantやw8a8展開はない**。LUTから引くためのindex、sign、scale、dの再配置である。
- `htp-repack.h:53-56` のコメントと式が **「one 456 B tile holds 32 rows x 32 k」**を明示。row sizeは `(ne0/32*456 +31)/32`。

**IQ4_XS** (`htp-repack.cpp:1475-1481`, IQ4_NL tile):

- `HTP_TENSOR_TILE_SIZE_IQ4_NL = 576` (`htp-tensor.h:22`)。
- 内訳: 4-bit nibble indices 512 B + per-row FP16 scale 64 B = **576 B**。
- `repack_4bit_wb_row` (`htp-repack.cpp:355-364`) は既存の4-bit nibbleをバイト対に並べ替えるだけで、8-bitへ展開しない。IQ4_XSのscaleは `f16(d * subscale)` を32 k-要素ごとに1個(2 B/row)保存する。

### 1 tileの被覆と計算式

`repack_kquant_to_tiled_grid` (`htp-repack.cpp:756-795`) は

- `n_col_tiles = ceil(ne1,32)/32`
- `n_k_tiles = ceil(ne0,32)/32`
- `matrix_size = n_col_tiles * n_k_tiles * tile_size`
- `for r ... pack_kt(..., row, kt % 8)`

とする。よって **1 tile = 32 rows (ne1) x 32 k-elements (ne0) = 1,024 elements**。全225 MUL_MAT重みの ne0 / ne1 は32の倍数なので、この2モデルではpaddingによる余分は0。

`repack後総bytes = sum_{225 weights} ceil(ne1/32) * ceil(ne0/32) * ne2 * ne3 * tile_bytes`。

- 対象は **225 MUL_MAT重みのみ**。F32 norm 65本は含めない。
- IQ3_S model: IQ3_S 192 + Q4_K 32 + Q6_K 1
- IQ4_XS model: IQ4_XS 188 + Q5_K 36 + Q6_K 1

### 225重みの総bytes内訳

| model | type | count | native bytes | repack後 bytes | repack/native |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ3_S | IQ3_S | 192 | 2,941,255,680 | 3,048,210,432 | x1.03636 |
| IQ3_S | Q4_K | 32 | 75,497,472 | 83,886,080 | x1.11111 |
| IQ3_S | Q6_K | 1 | 521,256,960 | 556,007,424 | x1.06667 |
| **IQ3_S total** | | **225** | **3,538,010,112** | **3,688,103,936** | **x1.04242** |
| IQ4_XS | IQ4_XS | 188 | 3,511,681,024 | 3,718,250,496 | x1.05882 |
| IQ4_XS | Q5_K | 36 | 253,755,392 | 276,824,064 | x1.09091 |
| IQ4_XS | Q6_K | 1 | 521,256,960 | 556,007,424 | x1.06667 |
| **IQ4_XS total** | | **225** | **4,286,693,376** | **4,551,081,984** | **x1.06168** |

### 比較と事前凍結基準

- **repack後bytes比 IQ3_S / IQ4_XS = 0.8103795864**。
- 名目比: 225重みネイティブ 0.825347、全tensor payload 0.825391、ファイルサイズ 0.825645（いずれも0.825）。
- repack後比は名目比を約 **-0.0150**（-1.8%）下回るが、これは IQ4_XS 側の方が相対的なタイル化増分が大きいため。どちらも「名目近く」で、w8a8展開級の2倍にはならない。
- **比 0.81038 <= 1.2 なので、事前凍結基準により候補B確定**。候補Aの >=2.0 は成立しない。
- W8.1の同session平均 per-forward は IQ3_S 381.7828 ms、IQ4_XS 135.5287 ms（**時間比 2.8170**）。もし候補Aの「実転送bytes膨張」で説明できるなら、比が2.82に近づく必要がある。実測のbyte比0.810はそうなっていない。名目の3.54GB x2.82 = 約9.98GB相当が流れた、という数字は静的見積り3.688GBと合わない。
- 参考として repack後bytesを使った実効帯域を再計算すると、IQ3_S **9.6602 GB/s**、IQ4_XS **33.5802 GB/s**、比 **0.28768**。同じ帯域なら IQ3_Sのper-forwardは **109.83 ms** になる計算だが、実測は381.78 ms。**repack後バイトで割っても帯域は揃わず、候補Aは崩れる**。
- この byte計算は重みタイルのみ。activation、context、workspace等は含まない。したがって Task Aのシステム全体の消費4.41-5.09GBとはそのまま一致しない。W8の「2倍級のrepack膨張はない」という観測とは整合する（コード上は IQ4_XSも +6.17%、IQ3_S +4.24%の小幅増）。

## 3. コード引用（開始HEAD上の該当行）

- `ggml/src/ggml-hexagon/htp-repack.cpp:1673-1674`: IQ3_S 456 B tileのコメント（8 planes of32 B grid indices, 32 rows x4 B signs, 32 rows x1 B index high bits, 32 scale bytes,4 FP16 d）。
- `ggml/src/ggml-hexagon/htp-repack.cpp:1686-1695`: `qs`/`signs`/`qh`/`scales`/`d` を置換のみでコピーする本体。dequant/w8a8変換なし。
- `ggml/src/ggml-hexagon/htp-repack.cpp:1475-1480`: IQ4_XS -> IQ4_NL tile、`repack_4bit_wb_row` とFP16 scale。
- `ggml/src/ggml-hexagon/htp-repack.cpp:355-364`: 4-bit nibbleのbit-pair再配置。
- `ggml/src/ggml-hexagon/htp-repack.cpp:768-770, 789-791`: tile数と被覆の定義。
- `ggml/src/ggml-hexagon/htp-repack.cpp:756-795`: 汎用tiled grid walker。
- `ggml/src/ggml-hexagon/htp-repack.h:53-56`: IQ3_S 1 tile = 32 rows x 32 k、row size式。
- `ggml/src/ggml-hexagon/htp/htp-tensor.h:61`: `HTP_TENSOR_TILE_SIZE_IQ3_S 456`と内訳。
- `ggml/src/ggml-hexagon/htp/htp-tensor.h:22`: `HTP_TENSOR_TILE_SIZE_IQ4_NL 576`。

引用全文と行番号は `evidence/w82-20261225-repack-bytes.json` の `code_quotes` に、ソースSHA256とともに保存した。

## 4. 判定の統合と引き継ぎ

| 材料 | 実測 | 基準 | 結果 |
| --- | ---: | --- | --- |
| Task B repack後bytes比 (主軸) | **0.81038** | <=1.2 -> B / >=2.0 -> A | **B確定** |
| Task A steady消費差 (参考) | pair1 -0.4906GB / pair2 -0.6627GB / 平均 -0.5766GB | 名目 -0.7487GB / A側 +1.5GB | 負で名目方向、A不支持、B寄り |
| Task A 観測ピーク差 (参考) | 平均 -0.8157GB | ピークは判定に使わない | 名目により近いが1s取りこぼしあり |

- **結論: 候補B（計算律速へ切り替わった）**。W8.1の0.293帯域比は、w8a8級に膨れた実転送bytesでは説明できない。IQ3_Sの3.54GB級はほぼそのまま（3.688GB）で、しかも実際のper-forwardは名目同帯域から3.48倍遅い。
- 引き継ぎ: hexagon-llamacpp帯域レーンでは **IQ3系デコードカーネルのコスト**（LUT参照、sign/scale適用、命令数、レジスタ/スケジューラ、命令発行制約等）が主レバー。repack形式の見直し（展開の廃止・別中間形式・HVX側ストリーム展開）は、今回のデータでは主因の解消策にならない。
- 未確定: どのデコード命令/参照がボトルネックか、サイクル数、LUTキャッシュ挙動、機種固有の命令レイテンシは未取得。**実機の追加計装は別承認**。本Wはそのための判断材料を提示するに留める。

## 5. 規律・逸脱

- 本Wで実機、adb、gate、画面設定、clock読み取り、GUI profiler、新規量子化、速度再測定はしていない。既存の W8.1 run5データのみ使用。
- ソース・probe・ggml/hexagon・examples・Box・07-production-preset は不改変。追加は `llada-htp/phase08-diag/` の報告書・スクリプト・evidenceのみ。
- Task Aのsteady定義は最初の`diffusion step`から最後のstep+0.1s。これは load+repack が完了している時間帯を既存ログのステップ時刻で切り出すため。1秒サンプルのため、repackの瞬間ピークは取りこぼしうる。ピークは参考値のみ。
- Task Aの絶対MemAvailableは3.55GB tmpfsの影響を受けるが、各runの前後差で比較した。pair2の開始前値はpair1終了直後の状態で、pair1と同じ絶対値ではない。
- 最初に `3.55-4.29GB` としていた名目差は、census/exact byte計算では **-0.748683264 GB**。数値はこのexact値で比較した。
- `git` の作業前状態は clean、開始HEAD `2aa722eb2f6ed3ca8e36203771267156fa25a81a`。W8.2の追加ファイルは他Wのcommitには混ぜない。

## 6. Evidence

- [w82-20261225-mem-analysis.json](evidence/w82-20261225-mem-analysis.json): 4 runの全MemAvailable系列、active window、steady中央値、run中消費、観測ピーク、pair差、事前固定値との比較。
- [w82-20261225-repack-bytes.json](evidence/w82-20261225-repack-bytes.json): tile形式、被覆、225重みの内訳と総bytes、比、コード引用、ソースSHA256。
- スクリプト: [15_w82_mem_analysis.py](scripts/15_w82_mem_analysis.py), [16_w82_repack_bytes.py](scripts/16_w82_repack_bytes.py)。
- 入力: [W8.1 session analysis](evidence/w81-20261224-session-analysis.json), [W8.1 IQ3_S census](evidence/w81-20261224-iq3s-type-census.json), [W8 IQ4_XS census](evidence/w8-20261223-type-census.json), および [W8.1 run5 device evidence](evidence/w81-20261224-device-run5/) の4本の `clock_mem.tsv` とログ。

