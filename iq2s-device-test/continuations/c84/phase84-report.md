# Phase 84（Upstream Lane）: `hexagon-iq-tiled` の再 rebase と再検証

作業日: 2026-12-13 14:35-。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-r84`（branch `codex/c84-rebase2`）。
旧 base `a9d9b7e28`、新 base `6790357d4`（実施時点の上流 master）。

## 0. 結論

- 目標1（再 rebase）は**完了**。`6790357d4` の上に 6 コミットを載せ替え、差分は旧と同規模（22 files +2067/-29）。コミット 5・6 は range-diff で完全一致。
- 衝突は 8 箇所、すべて「両側が同じ switch / 型リストに 1 行ずつ足した」形で、両側を残して解決した（IQ4_XS と PR 4 型が同居）。
- 意味的確認: 融合可否の 3 箇所は refactor 後も `htp_mm_hmx_lut_bytes_raw` を比較している。**IQ4_XS は LUT を持たない**ので混合融合の可否に影響しない。
- 目標2 は**未完**。融合ペア行列 15 組と形状 5 種は PASS（`iq2_s+iq3_s` は融合せず完走、同型は融合継続）。tbo は未実施、恒等 probe は 36 組中 8 組で中断。
- **14:52 に端末がオフラインになり、復旧していない**（ping 不通、adb 10060）。目標3（27B A/B/A）も未実施。
- したがって**目標4の force-push は実施しない**。`hexagon-iq-tiled` は旧 6 コミット `e79ceba83` のまま。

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
- 上流既存型だけのペアで挙動が変わるもの: 0 件（旧 base で LUT を持っていたのは IQ2_XXS のみ）。

## 4. ビルドと正確性ゲート

### 4.1 ビルド

§9.1 レシピ（SDK CMake 3.28.3 / NDK 29 / `PREBUILT_LIB_DIR=toolv19_v81` / `armv8.6-a+dotprod+i8mm`）。

| set | 元 | build dir | base | cpu | hexagon | ggml | skel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r84 (A) | `bcea40de3` | `llama.cpp-r84/build/r84` | aefe1697 | d3e80606 | ab7b799f | d9179a46 | cdeaa2c5 |
| u84 (B) | `6790357d4` | `llama.cpp-u84/build/u84` | 391b528b | ce07d6b1 | 00edc424 | (未ビルド) | 6a6967ab |

- probe: `probe_fused` 4e96eaf4、`probe_identity` 27201630（r84 の bin に同居）。
- `test-backend-ops` は最初の実機 run に間に合わず、run 後にビルドした（`build/r84/bin/test-backend-ops`）。このため P3 は当該 run で未実施（§4.4）。

### 4.2 sdot ガード

```
cache: GGML_CPU_ARM_ARCH:STRING=armv8.6-a+dotprod+i8mm
sdot:  1120 (expected 1124)
WARN: sdot count 1120 differs from the Phase 64 expectation 1124
GUARD PASS
```

**r84 と u84 の両方が 1120** で、差は上流 base の移動によるもの。`a9d9b7e28` では 1124 だったが、`6790357d4` の CPU ソースでは 1120 になる（PR は CPU 側を触っていない）。ガード本来の目的（dotprod が有効・`GGML_CPU_ARM_ARCH` が効いている）は満たしている。指示書の 1,124 は旧 base の値なので、この差は記録のみ。

### 4.3 P1: 融合ペア行列（融合 ON / OFF、m=64 k=256 n=16）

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
- `iq4_xs+iq2_xxs` だけ ON/OFF でハッシュが違う。どちらも融合していない（`nx_on=0`）のに差が出るので、**NX 以外の融合（epilogue 系）が効いている**と見られる。差はごく小さく（max_rel 0.690 対 0.689、不一致数は同じ 66）、本 PR の比較変更とは無関係（このペアの判定は前後とも「拒否」で変わらない）。**再現性は未確認**（デバイス喪失のため。§4.5）。

### 4.4 P2: `iq2_s + iq3_s` の形状掃引（クラッシュしないこと）

| 形状 | 結果 |
| --- | --- |
| m=16 k=1024 n=1 | 0 mismatch、NX 0 |
| m=64 k=1024 n=8 | 5 mismatch、NX 0 |
| m=256 k=1024 n=1 | 10 mismatch、NX 0 |
| m=512 k=1024 n=16 | 45 mismatch、NX 0 |
| m=64 k=1024 n=64 | 35 mismatch、NX 0 |

`dspqueue` / `Aborted` / `0x2e` は 0 件。Phase 82 と同じく、融合しない経路で完走する。

### 4.5 目標2 の未完了部分と、デバイス喪失

- P3（tbo 5 型 + iq4_xs）: **未実施**。当該 run では `test-backend-ops` が未ビルドで、push できていなかった（EXIT=127 を 6 件記録）。
- P4（`probe_identity` 36 組）: **8 組で中断**。r=64/128 x k=256 x n=1/2/16/64 の 8 組はすべて 0 mismatch。9 組目（r=256 k=256 n=1）の直前で `adb: device offline` になり、以降 28 組は空出力。
- 14:52 に端末がオフライン。14:55 の時点で `adb connect` が 10060 で失敗、ping も 100% loss。15:04 に `adb kill-server` / `start-server` と再接続を試したが復帰せず。ゲートは 15:04 に強制解放（保持者 pid は死亡確認済み）し、以降 free。
- 端末は Wi-Fi 上（PC は 192.168.55.16、GW .1）。.11 と .1 は ping に応答するが 5555 は閉、mDNS でも検出されない。**`adb tcpip 5555` の状態が失われた（再起動相当）と見られる**。復旧には端末側の操作が要る。

## 5. 27B 実機 A/B/A

**未実施。** 目標3 は端末が必要で、14:52 以降オフラインのため実行できていない。Phase 83 の基準（A=6 コミット、B=素の master、CPU 参照、TOKEN id `3404/3655/364/11`）はそのまま使える状態で、`p84_27b.sh` と `p84_evid.sh`（モデル pin と `p84_cleanup.sh` 入り）を用意済み。

## 6. 判定

| 目標 | 状態 |
| --- | --- |
| 1 再 rebase | **完了**（6 コミット、差分 22 files +2067/-29、衝突 8 箇所を両側保持で解決） |
| 2 正確性ゲート | **未完**（P1/P2 は PASS、P3 未実施、P4 8/36） |
| 3 27B A/B/A | **未実施**（端末喪失） |
| 4 force-push | **実施しない**（目標2・3 が揃っていないため） |

`hexagon-iq-tiled` は旧 6 コミット `e79ceba83` のまま（旧 tip は `refs/deleted/hexagon-iq-tiled-e79c` に退避済み）。

## 7. やっていないこと / 確定していないこと

- P3（tbo 6 型）と P4 の残り 28 組。
- 27B A/B/A 一式（splits、TOKEN id、クラッシュ有無）。
- `iq4_xs+iq2_xxs` の ON/OFF 差の再現性確認と原因（NX 以外の融合と見ているが未確定）。
- 端末が落ちた原因。恒等 probe の r=256 k=256 n=1 の直前で切れており、その形状が引き金かは不明（Phase 82 の同じ掃引では完走している）。
- 速度測定、NGL 掃引、32x4 カーネル、graph fusion 移植、LUT 種別比較への精密化（指示どおり対象外）。
