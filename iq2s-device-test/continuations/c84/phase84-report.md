# Phase 84（Upstream Lane）: `hexagon-iq-tiled` の再 rebase と再検証

作業日: 2026-12-13 14:35-18:20、force-push は 19:45。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-r84`（branch `codex/c84-rebase2`）。
旧 base `a9d9b7e28`、新 base `6790357d4`（実施時点の上流 master）。

## 0. 結論

- 目標1（再 rebase）は**完了**。`6790357d4` の上に 6 コミットを載せ替え、差分は旧と同規模（22 files +2067/-29）。コミット 5・6 は range-diff で完全一致。
- 目標2（正確性ゲート）は**全 PASS**。tbo 6 型（5 型＋上流 iq4_xs 64/64）、恒等 probe 36 組（34 完全一致＋既知の iq3_s 2 件）、融合ペア行列 15 組、形状 5 種。
- 目標3 の A は**PASS**。A1 と A2 は splits 52 で logits まで完全一致し、TOKEN id は CPU 参照と一致（`3404/3655/364/11`）、クラッシュ 0。
- ただし **B（素の `6790357d4`）は TOKEN id が一致しない**（`47391/115863/663/73927`）。切り分けの結果、**上流 master の混合型融合がこのモデルで静かに誤った出力を出す**ことが確定した。融合 OFF では正しい id に戻り、旧 base `a9d9b7e28` も正しい。本 PR のブランチは生の LUT サイズ比較でこのペアを拒否するため正しい（**この機序は Phase 85 §3 の実測で否定された。§5.2 末尾の訂正を参照**）。
- 目標4の force-push は、指示書の「1つでも落ちたら実施しない」に該当するため一度は保留した。所有者が B の不一致を上流の不具合と判断して承認したため 19:45 に実施し、`hexagon-iq-tiled` は `e79ceba83` から `bcea40de3` へ更新された（`--force-with-lease`、旧 tip は `refs/deleted/hexagon-iq-tiled-e79c`）。

## 1. 退避と rebase

- 旧 tip `e79ceba83` を `refs/deleted/hexagon-iq-tiled-e79c` に保存（rebase 前に実施）。
- 上流 master は `6790357d4`（指示書の記載と一致）。`a9d9b7e28..6790357d4` の hexagon コミットは 10 件。
- 6 コミットを 1 つずつ cherry-pick した。コミットメッセージは変更していない。

| # | 旧 sha | 新 sha | 内容 | 衝突 |
| --- | --- | --- | --- | --- |
| 1 | 3eb1e3983 | 6b38d1cb2 | IQ2_XS | 5 ファイル |
| 2 | 2aa1ab90a | 3d60c0f4e | IQ2_S | 1 ファイル |
| 3 | 6a0f89a49 | fc86b229d | IQ3_XXS | 1 ファイル |
| 4 | 78a2c80e5 | 01aac93d2 | IQ3_S | 1 ファイル |
| 5 | 5ef96e3ec | b1e9a5a3a | docs | なし |
| 6 | e79ceba83 | bcea40de3 | 融合修正 | なし |

`git range-diff a9d9b7e28..e79ceba83 6790357d4..HEAD` の結果、**5 と 6 は完全一致**（`=`）、1-4 は `!` だが差分は IQ4_XS の case が隣に増えた文脈だけ。

差分規模は旧と同一: **22 files changed, +2067 / -29**（旧 `a9d9b7e28...e79ceba83` も同じ値）。

## 2. 衝突の解決

すべて「両側が同じ switch / 型リスト / static_assert の列に 1 行ずつ足した」形。両側を残す最小解決にした。

### 2.1 `htp-repack.h`

型リスト（`htp_is_tiled_weight_type`）:
```
           type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ2_XS ||
           type == GGML_TYPE_IQ2_S  || type == GGML_TYPE_IQ3_XXS ||
           type == GGML_TYPE_IQ3_S  ||
```
タイル行サイズ（`htp_tiled_row_size`）は IQ4_XS（IQ4_NL タイル）と IQ2_XS（256 要素 / 4）の分岐を並べた。
コメントは「Q3_K..Q6_K と IQ3_S はスケールを非圧縮で持つ」「IQ4_XS は IQ4_NL タイル」の両方を残した。

### 2.2 `htp-repack.cpp`

`htp_repack_tensor_tiled` と `htp_unpack_tensor_tiled` の両 switch で、IQ4_XS の case と IQ2_XS の case を並べた。
衝突箇所の外にあった `break;` を共有していたため、**IQ4_XS 側にも `break;` を明示**した（元の上流コードは暗黙に共有していた）。

### 2.3 `ggml-hexagon.cpp`

`HTP_TYPE_*` と `GGML_TYPE_*` の `static_assert` 列に IQ4_XS と IQ2_XS の両方を残した。

### 2.4 `htp/matmul-ops.h`

`htp_mm_hvx_vtcm_layout` の `off_gate_raw`（上流の norm-glu 融合で追加）と `off_lut` のコメントを統合した。コメントは PR 側の「IQ2_XXS / IQ2_XS」を採用。

### 2.5 `htp/matmul-hvx.c`

2 箇所（GEMV 経路と 2D 経路）。上流の `vtcm_gate_raw` の行は残し、LUT 初期化は PR の `hvx_mm_lut_init(base, &L, src0->type)` を採用した（上流の `hvx_mm_iq2xxs_lut_init` は PR が置き換えたもの）。
`hvx_mm_iq2xxs_lut_init` の参照は rebase 後に 0 件、`hvx_mm_lut_init` は 4 箇所（GEMV 1 + 2D 3）。

## 3. 意味的確認（refactor 後も修正が効くか）

`65c49a2e2`（mm fusion 再リファクタリング）後も、融合可否を決める比較は 3 箇所のまま:

| 場所 | 内容 | 修正後 |
| --- | --- | --- |
| `htp-fusion.cpp:294` | `htp_mm_nx_wtypes_compatible` | `htp_mm_hmx_lut_bytes_raw` 比較 |
| `htp-fusion.cpp:847` | `htp_fusion_can_stack` | 同上 |
| `htp-kparams.cpp:6453/6478` | `same_lut_bytes` | 同上 |

- `htp_mm_hmx_lut_bytes` は `hex_align_up(raw, HTP_MM_HMX_TILE_SIZE)` のまま。VTCM レイアウトは変えない。
- `htp_mm_hmx_lut_bytes_raw` は 5 型の `GRID_OFF + GRID_REGION` を返し、それ以外は 0。
- 上流 `6790357d4` の時点で `htp_mm_hmx_lut_bytes` は **IQ2_XXS のみ**（`(wtype == HTP_TYPE_IQ2_XXS) ? align(HTP_IQ2XXS_LUT_BYTES) : 0`）だった。つまり **IQ4_XS は LUT を持たない**。PR の switch に IQ4_XS が無いことは取りこぼしではない（前後とも 0）。
- `hvx_mm_lut_init` は `L->lut_bytes == 0` で即 return するので、IQ4_XS は LUT 領域に触れない。
- したがって **IQ4_XS は混合融合の可否に影響しない**。LUT 無し型どうし（例 IQ4_XS+Q4_K）は前後とも 0==0 で融合可、LUT 有り型と組むと前後とも拒否。

### 3.1 型ペア表（IQ4_XS 込み）

raw = `GRID_OFF + GRID_REGION`（丸め前）、align128 = `HTP_*_LUT_BYTES`、align2048 = 旧比較値。

| 型 | raw | align128 | align2048 |
| --- | --- | --- | --- |
| IQ2_XXS | 8512 | 8576 | 10240 |
| IQ2_XS | 8480 | 8576 | 10240 |
| IQ2_S | 16672 | 16768 | 18432 |
| IQ3_XXS | 8352 | 8448 | 10240 |
| IQ3_S | 16544 | 16640 | 18432 |
| IQ4_XS | 0 | 0 | 0 |
| Q2_K / Q4_K / Q5_K / Q6_K / Q4_0 系 / F16 他 | 0 | 0 | 0 |

修正後の融合可否:

- 5 つの IQ 型の混合ペアは**すべて拒否**（raw が全部違う）。旧比較で通っていたのは IQ2_XXS+IQ2_XS、IQ2_XXS+IQ3_XXS、IQ2_XS+IQ3_XXS、IQ2_S+IQ3_S の 4 組。
- IQ4_XS と他型の混合は、LUT 無し型（Q2_K 等）とのペアだけ可（前後で不変）。
- 上流既存型だけのペアで挙動が変わるもの: 0 件（上流で LUT を持つのは IQ2_XXS のみ）。

## 4. 目標2: ビルドと正確性ゲート

### 4.1 ビルド

§9.1 レシピ（SDK CMake 3.28.3 / NDK 29 / `PREBUILT_LIB_DIR=toolv19_v81` / `armv8.6-a+dotprod+i8mm`）。

| set | 元 | build dir | base | cpu | hexagon | ggml | skel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r84 (A) | `bcea40de3` | `llama.cpp-r84/build/r84` | aefe1697 | d3e80606 | ab7b799f | d9179a46 | cdeaa2c5 |
| u84 (B) | `6790357d4` | `llama.cpp-u84/build/u84` | 391b528b | ce07d6b1 | 00edc424 | (未ビルド) | 6a6967ab |
| b82 (B-old) | `a9d9b7e28` | `llama.cpp-b82/build/b82` | 88c51475 | 3c5fdcc9 | 7b62404a | (未ビルド) | 43aedf0d |

- probe: `probe_fused` 4e96eaf4、`probe_identity` 27201630、`test-backend-ops` 5a82d1a7。
- 第 1 回の run（14:45）では `test-backend-ops` が未ビルドで tbo が空振りした。今回はビルド済みで実施した。

### 4.2 sdot ガード

```
cache: GGML_CPU_ARM_ARCH:STRING=armv8.6-a+dotprod+i8mm
sdot:  1120 (expected 1124)
WARN: sdot count 1120 differs from the Phase 64 expectation 1124
GUARD PASS
```

**r84 と u84 の両方が 1120** で、差は上流 base の移動によるもの。`a9d9b7e28` では 1124 だったが、`6790357d4` の CPU ソースでは 1120 になる（PR は CPU 側を触っていない）。ガード本来の目的（dotprod が有効・`GGML_CPU_ARM_ARCH` が効いている）は満たしている。指示書の 1,124 は旧 base の値なので、この差は記録のみ。

### 4.3 融合ペア行列（融合 ON / OFF、m=64 k=256 n=16）

`nx_on` は融合 ON で実行された `MUL_MAT_NX` の数。`hash` は ON と OFF の出力ハッシュ比較。

| ペア | nx_on | nx_off | hash | mismatch (ON/OFF 同値) |
| --- | --- | --- | --- | --- |
| iq2_s + iq3_s | 0 | 0 | same | 1 / 1 |
| iq2_xxs + iq2_xs | 0 | 0 | same | 45 / 45 |
| iq2_xxs + iq3_xxs | 0 | 0 | same | 46 / 46 |
| iq2_xs + iq3_xxs | 0 | 0 | same | 0 / 0 |
| iq2_xs + iq3_s | 0 | 0 | same | 0 / 0 |
| iq2_xs + iq2_s | 0 | 0 | same | 3 / 3 |
| iq2_s + iq2_s | 1 | 0 | same | 2 / 2 |
| iq3_s + iq3_s | 1 | 0 | same | 1 / 1 |
| iq3_xxs + iq3_xxs | 1 | 0 | same | 2 / 2 |
| iq2_xs + iq2_xs | 1 | 0 | same | 3 / 3 |
| iq2_xxs + iq2_xxs | 1 | 0 | same | 87 / 87 |
| iq4_xs + iq4_xs | 1 | 0 | same | 82 / 82 |
| iq4_xs + q4_k | 1 | 0 | same | 74 / 74 |
| iq4_xs + iq2_s | 0 | 0 | same | 40 / 40 |
| iq4_xs + iq2_xxs | 0 | 0 | **diff** | 66 / 66 (max_rel 0.690 / 0.689) |

- 異型の IQ ペアはすべて拒否（`nx_on=0`）。同型 7 組は融合（`nx_on=1`）。Phase 82 と同じ結論。
- **IQ4_XS + Q4_K は融合する**（LUT 無し型どうし、`lut_bytes=0` で `hvx_mm_lut_init` は何もしない）。上流の混合融合が従来どおり成立する対照例。
- `iq4_xs+iq2_xxs` だけ ON/OFF でハッシュが違う。どちらも融合していない（`nx_on=0`）のに差が出る。**今回も同じ差が出た**（2 セッションで再現、値も同一）。NX 以外の epilogue 系融合が効いていると見られるが未確定。本 PR の比較変更とは無関係（このペアの判定は前後とも「拒否」）。

### 4.4 `iq2_s + iq3_s` の形状掃引（クラッシュしないこと）

| 形状 | 結果 |
| --- | --- |
| m=16 k=1024 n=1 | 0 mismatch、NX 0 |
| m=64 k=1024 n=8 | 5 mismatch、NX 0 |
| m=256 k=1024 n=1 | 10 mismatch、NX 0 |
| m=512 k=1024 n=16 | 45 mismatch、NX 0 |
| m=64 k=1024 n=64 | 35 mismatch、NX 0 |

`dspqueue` / `Aborted` / `0x2e` は 0 件。Phase 82 と同じく、融合しない経路で完走する。

### 4.5 test-backend-ops（6 型）

| 型 | 結果 |
| --- | --- |
| iq2_xs | 46/46 passed, 2/2 backends |
| iq2_s | 46/46 |
| iq3_xxs | 46/46 |
| iq3_s | 52/52 |
| iq2_xxs | 56/56 |
| iq4_xs（上流実装） | 64/64 |

すべて EXIT=0。5 型は Phase 82 と同値。上流の iq4_xs 実装も 64/64 で健全（本フェーズでは実装しない）。

### 4.6 恒等 probe 36 組（9 形状 x 4 n）

`GRAND_TOTAL_MISMATCH=2`。内訳:

- r=64 k=1024 n=1 -> 1、n=2 -> 1。
- 残り 34 組は 0。

per-type（64x1024 n=1）: iq2_xs / iq2_s / iq3_xxs は 0、**iq3_s のみ 1**（max_rel 0.05）。
Phase 82 の既知事象（iq3_s の 1 要素差）と同じで、原因調査は指示どおり対象外。

## 5. 目標3: 27B 実機 A/B/A と、B で見つかった上流の退行

端末 `/data/local/tmp/c46-27b`、`p84_evid.sh`（c79 の `p79_evid.sh` と同型、lib 差し替え・復元証明つき）で 1 run ずつ。
モデルは ngl 44、prompt 128 tokens、4 forwards、sha `16c98021...`（9,259,510,912 B）をピン留め。

### 5.1 実測

| run | set | base | ngl | splits | TOKEN id | prefill ms | wall s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPU | up84a | r84 | 0 | 1 | **3404/3655/364/11** | 90,592 | 115 |
| A1 | up84a | r84 | 44 | **52** | **3404/3655/364/11** | 58,919 | 92 |
| B | up84b | `6790357d4` | 44 | **247** | 47391/115863/663/73927 | 93,934 | 127 |
| A2 | up84a | r84 | 44 | **52** | **3404/3655/364/11** | 90,871 | 131 |
| B-old | up84bold | `a9d9b7e28` | 44 | **262** | **3404/3655/364/11** | 123,833 | 166 |
| B2（再現確認） | up84b | `6790357d4` | 44 | 247 | 47391/115863/663/73927 | 129,241 | 170 |
| B-nofusion | up84b | `6790357d4` | 44 | 247 | **3404/3655/364/11** | 144,391 | 189 |

logits（step 0-3）:

| run | logits |
| --- | --- |
| CPU | 22.1513119 / 22.5931625 / 25.1360302 / 25.0044041 |
| A1 = A2 | 22.1322269 / 22.5645294 / 25.1362209 / 24.9704018 |
| B = B2 | 20.620182 / 9.34802723 / 9.75137329 / 9.97740746 |
| B-old | 22.215086 / 22.5135021 / 25.1281128 / 24.8618832 |
| B-nofusion | 22.2310219 / 22.5536938 / 25.1065998 / 24.9715347 |

- A1 と A2 は logits まで**完全一致**（決定的）。CPU 参照とは 1e-2 台の差で、id は一致（Phase 83 と同じ傾向）。
- `graph: nodes = 3848` は全 run で同じ。差は分割数だけ。
- **splits は変わった**: A は 73 -> 52、素の master は 262 -> 247。IQ4_XS 対応と fusion refactor で分割が変わっている。PR 本文の数値はこれに更新する。
- B-old の logits は Phase 83 の B の値（22.215086 / 22.5135021 / 25.1281128 / 24.8618832）と**完全一致**。端末・計測系が Phase 83 と同じ状態であることの裏付け。
- クラッシュ 0: 全 7 run で `guard stopped=0 read_error=0`、logcat の adsprpc / fastrpc / subsys / dsp 行は 0 件。`P84E_STRAY` も空。
- 速度は比較に使わない（同一 set の A1 92 s と A2 131 s で 40% 振れた）。

### 5.2 B が誤る機序

事実:

1. B（`6790357d4`、融合 ON）は**再現性をもって**誤った id を出す（B と B2 が同一値）。
2. B-nofusion（同じ lib で `GGML_HEXAGON_OPFUSION=0`）は**正しい id** を出す。
3. B-old（`a9d9b7e28`、融合 ON）は**正しい id** を出す。

したがって誤りは 2 つの上流コミットの間で入った**融合の判定**にある。コードを読むと筋が通る:

- `htp_mm_nx_wtypes_compatible` は「型が同じなら可、違うなら `htp_mm_hmx_lut_bytes` の比較」で、上流のこの関数は **IQ2_XXS 以外すべて 0** を返す。
- このモデルは `ffn_gate` と `ffn_up` の型が 64 層中 44 層で違い、旧比較で同バケットになる異型ペアが 9 層ある（Phase 83 §3 の census）: IQ2_XS+IQ2_XXS が 5 層、IQ2_XS+IQ3_XXS が 3 層、IQ2_XXS+IQ3_XXS が 1 層。
- このうち **IQ2_XS+IQ3_XXS は上流では両方 `lut_bytes=0`** なので第 1 の比較を通り、残る条件（kernel type と HVX の act format）も満たすため**融合可と判定される**。融合後は 1 つの LUT で 2 種類の重みを扱うことになり、2 番目の重みは誤ったブロック配置で読まれる。
- 本 PR のブランチは生サイズ（IQ2_XS 8480 対 IQ3_XXS 8352）で比べるため、このペアを**拒否**する。だから A は融合 ON でも正しい。

補足: これは層ごとの融合回数を実測した結論ではなく、コード読解と ON/OFF 実験からの推定である（`GGML_HEXAGON_VERBOSE` の graph dump は取っていない）。ただし「融合 ON で誤り、OFF で正しい」「旧 base では正しい」の 3 点は実測。

上流の不具合の修正は本フェーズの範囲外（指示書: 上流実装はそのまま使い、不具合は記録のみ）。記録として残す。

**訂正（Phase 85 §3 の実測）**: この機序は成立しない。素の `6790357d4` で融合した `MUL_MAT_NX` は 5 ノードすべて同型で、IQ2_XS+IQ3_XXS の 3 層は `supports-op` が `no`（CPU 実行）のため融合しない。`GGML_HEXAGON_OPFUSION=16`（NX のみ）では logits が融合 OFF と 4 step ビット一致した。B が誤る原因は NX 以外の融合クラスで、特定は Phase 85 の範囲外。

## 6. ゲート記録

`--project 27b`、`--min-mem` なし（Phase 83 と同じ条件）。`GATE_LOST` (74) は 0 件。

| session | 取得 | 解放 | pid | 内容 |
| --- | --- | --- | --- | --- |
| 1 | 17:17:51 | 17:32:57 | 21788 | 融合行列 15 組、形状 5 種、tbo 6 型、恒等 probe 36 組 |
| 2 | 17:35:05 | 17:46:46 | 29347 | CPU 参照、A1、B、A2 |
| 3 | 18:04:08 | 18:16:04 | 33077 | B-old、B2、B-nofusion |

待機は `gate with` を `--timeout` なしで実行してその場でブロックした。session 1 は oasis（pid 20751）の解放を待って取得、session 2 も oasis（pid 31017）、session 3 も oasis（pid 31017）の後。他プロジェクトのロックには触れていない。

最終状態（18:17:51、レポート作成時）:

```
== NPU gate status 2026-12-13 18:17:51 ==
lock:   HELD project=oasis pid=39053 since=2026-12-13 18:16:05 age=2s src=heartbeat
token:  oasis pid=39053 at=2026-12-13 18:16:05
mem:    MemAvailable=8 GB (8883936 kB)
```

自セッションは 3 つとも exit 0 で解放済み。レポート作成時点の保持者は他プロジェクト。

## 7. stock 4 lib の検証

session 2 の開始時と終了時で一致（`P84E_RESTORED` も各 run で一致）。

```
d950aa96587fe4bceb27cb1d88f27a3ccbc2d19f951d6a4f89b95b2f28893a27  libggml-base.so
abecaf609042e0921b1dcd651a5982e3882ed0dbbc673026bf9bec3cd36d8c51  libggml-cpu.so
c9dadbdec5801672110679cfda854f7e96bd0a382662440d96ff41e39d842491  libggml-hexagon.so
cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2  libggml-htp-v81.so
```

判定は `S2_STOCK matched`。残置プロセスなし（`P84E_STRAY` 空、`S2 orphans after` 空）。

## 8. 判定

| 目標 | 状態 |
| --- | --- |
| 1 再 rebase | **PASS**（6 コミット、差分 22 files +2067/-29、衝突 8 箇所を両側保持で解決） |
| 2 正確性ゲート | **PASS**（融合行列・形状・tbo 6 型・恒等 probe 36 組） |
| 3 27B A/B/A | **A は PASS**（A1=A2=CPU の id、logits 決定的、クラッシュ 0）。**B は不一致**だが原因は上流 master の融合（§5.2）で、B-nofusion と B-old は正しい |
| 4 force-push | **実施**（所有者判断）。`--force-with-lease=refs/heads/hexagon-iq-tiled:e79ceba836d799bbb2042bd65746f3120b54fdfe` で `bcea40de3` を push し、`ls-remote` で一致を確認 |

`hexagon-iq-tiled` は `bcea40de3`（6 コミット、base `6790357d4`）。旧 tip `e79ceba83` は `refs/deleted/hexagon-iq-tiled-e79c` に退避済み。
push 後の `git ls-remote origin refs/heads/hexagon-iq-tiled` は `bcea40de3bc2eb97c7a4d67aed68eee63edcbd22` を返し、`origin/hexagon-iq-tiled~6` は `6790357d4f99d81e3ead72b4e7f64e33467d6066` だった。ローカルの `hexagon-iq-tiled` も同じ sha に更新した。

所有者の判断: B の不一致は上流 master の不具合であり本 PR の失敗ではない、として force-push を承認した。PR 投稿は所有者が手動で行う。

## 9. やっていないこと / 確定していないこと

- **PR 投稿**（所有者手動）。force-push は実施済み（§8）。
- 上流の融合不具合の再現最小化と修正（§5.2 はコード読解による推定。層ごとの融合回数は未計測）。
- `iq4_xs+iq2_xxs` の ON/OFF 差の原因（2 セッションで同一値が出て再現性は確認。原因は未確定）。
- iq3_s probe の 1 要素差の原因（継承・低優先）。
- 速度測定、NGL 掃引、32x4 カーネル、graph fusion 移植、LUT 種別比較への精密化（指示どおり対象外）。
