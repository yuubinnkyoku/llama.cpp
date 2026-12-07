# Phase 81（Upstream Lane）: hexagon-iq-tiled の rebase と #33861 込み再検証

作業日: 2026-12-08。作業場所: 新規 worktree `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c81`（branch `codex/c81-rebase`）。
基準: 上流 `ggml-org/llama.cpp` master `a9d9b7e28`（本フェーズ実施時点の最新。指示書作成時の `05446fd8b` から進んでいる）。
fork: `yuubinnkyoku/llama.cpp` master `cf2edfd07`。

## 0. 結論（先に）

- 目標1: rebase は**キャッシュ操作上は衝突0**だったが、**ビルドで意味的衝突が1件出た**。1行修正で解決した（§2.3）。
- 目標2: rebase 版で **test-backend-ops の対象5型が全件PASS**、恒等 probe は **36 形状中 34 が完全一致**。残り2件は IQ3_S の1要素差で、**rebase 前から存在する既存差**（§3.3）。
- 目標3: **BLOCKED**。標準モデル `Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf`（`16c98021`）が PC 全ドライブ・端末のどちらにも存在しない（§4）。
- 目標4: **本フェーズ最大の発見**。#33861 の混合型 fusion を IQ2_S + IQ3_S で踏むと、**DSP が FASTRPC エラー 0x2e で落ちる**。rebase 前の版では落ちない（§5）。
- **`hexagon-iq-tiled` への force-push は行っていない**。目標4が「いつでも投稿可」を否定したため（§7）。

## 1. 目標0: fork 標準 4 lib の sha256（端末を触る前に確認）

`llama.cpp-c80/libs/up80c/` の 4 本。指示書の期待値と一致した。

| lib | sha256（先頭8） | 期待 |
| --- | --- | --- |
| libggml-base.so | d950aa96 | d950aa96 |
| libggml-cpu.so | abecaf60 | abecaf60 |
| libggml-hexagon.so | c9dadbde | c9dadbde |
| libggml-htp-v81.so | cdc628a9 | cdc628a9 |

以後、この 4 本は変更していない。run 後も同値であることを確認した。

## 2. 目標1: rebase

### 2.1 前準備

- 旧 `hexagon-iq-tiled` HEAD `976f090941b3d2d5b5f8a0642f4c75e918238195` を `refs/deleted/hexagon-iq-tiled-old` に退避（解決確認済み）。
- `upstream/master` を fetch: `d80eed8d8` -> `a9d9b7e28`（48 コミット）。このうち `ggml/src/ggml-hexagon/` に触れたのは **#33861 `845648f8a` の1件のみ**（指示書の想定どおり）。

### 2.2 cherry-pick 結果（衝突0）

| 旧 | 新 | 件名（変更なし） |
| --- | --- | --- |
| `2e797c439` | `3eb1e3983` | hexagon: add tiled matmul for IQ2_XS |
| `120bdf758` | `2aa1ab90a` | hexagon: add tiled matmul for IQ2_S |
| `8e2414700` | `6a0f89a49` | hexagon: add tiled matmul for IQ3_XXS |
| `9bccdfd0f` | `78a2c80e5` | hexagon: add tiled matmul for IQ3_S |
| `976f09094` | `5ef96e3ec` | hexagon: document the IQ2/IQ3 tiled weight layouts |

- 差分の実測: `git diff upstream/master...HEAD` = **21 ファイル +2057/−25**（旧と同一）。
- `git patch-id --stable` が旧新で一致: `55aeadfaeebf5fcea23e1d438a8c87abed49c43c`。
- `tests/test-backend-ops.cpp` は 3 回 auto-merge（#33861 が同ファイルに触れていないため）。

### 2.3 ビルドで出た意味的衝突（1行）

`ggml/src/ggml-hexagon/htp/matmul-hmx-f16.c:2600`（`hmx_f16_mm_nx_2d` 内）。

- 旧 base の同関数はローカル `weight_type` を持っていた。
- **#33861 が同関数のローカルを `vtcm_wtype` に改名**した（`const int vtcm_wtype = (int) kparams->vtcm_wtype;`、現 L2543）。
- PR のハンクは `iq2xxs_lut_copy(base + L.off_lut)` を `htp_mm_lut_copy(base + L.off_lut, weight_type)` に置換しており、**テキストとしては衝突せず通るが、参照先の名前が消えている**。
- 修正: 同 1 行を `vtcm_wtype` に変更。`hmx_f16_mm_nx_2d` 以外の 3 箇所（L1333 `hmx_f16_mm_2d`、L2052 `nx_glu_2d`、L2778 `id_2d`）はローカル `weight_type` が残っているため**そのままが正しい**。コンパイラが止めたのは L2600 のみで、他 3 箇所は `weight_type` でコンパイルが通ることを確認した。
- この修正は **IQ2_XS コミット（`3eb1e3983`）に fixup で畳み込んだ**。5 コミット構成と件名は維持している（全体差分は +2057/−25 のまま）。
- ビルドで `matmul-hmx-f16.c.obj` が生成されたことを確認済み。

### 2.4 上流 #33861 のコードが生きていることの確認

rebase 後ツリーで両者が共存している:

- #33861 側: `kparams->vtcm_wtype`（`htp-kparams.cpp` L936/967/1406）、`htp_mm_weight_has_offset`（`matmul-ops.h` L295）。
- PR 側: `GGML_TYPE_IQ3_S`（`htp-kparams.cpp` L1180/1236）、`htp_tiled_row_size`（`htp-repack.h` L47）、**IQ3_S の case が生きている**（`HTP_TENSOR_TILE_SIZE_IQ3_S` を使用。Phase 79 のバッファオーバーラン修正の回帰確認）。

## 3. 目標2: 再ビルドと正確性ゲート

### 3.1 ビルド

§9.1 レシピ（SDK 付属 CMake 3.28.3 / NDK r29 / `PREBUILT_LIB_DIR=toolv19_v81` / `armv8.6-a+dotprod+i8mm` / `GGML_OPENMP=OFF`）。`build/c81b`。

- ビルド対象は `ggml/src/ggml-hexagon/CMakeFiles/htp-v81` と `test-backend-ops` のみ。`all` を叩くと v73/v75 の HTP 変種が intrinsic 不足で落ちる（既存 c80 ビルドも v81 しか生成していないことを確認済み）。
- 生成物 sha256:

| lib | sha256 |
| --- | --- |
| libggml-base.so | `43881e85009ccb9213380325cfc6ea04e7ec2569b4d5f397e134698d65a03a04` |
| libggml-cpu.so | `6086e5b5b8b0fdf81fd27b4799b4d88303b63e371032ead92ba6036a2b9ed29c` |
| libggml-hexagon.so | `dba8ffcc9bb2faea0605cb90aaeab6baf079cce85078ef59444d9a1c87e8119b` |
| libggml-htp-v81.so | `041dd48aeb7417b1d8a25dfc76484cefd933abc93457f58fe3bab1a696b05fc3` |

### 3.2 sdot カウント: 1124（指示書の 1120 と不一致）

`llvm-objdump -d libggml-cpu.so | grep -c sdot` = **1124**。指示書の期待値は 1120 だった。

既存の上流ビルドと比較した結果、**1124 が上流ビルドの再現値**である:

| lib | sdot |
| --- | --- |
| Phase 80 `up80a`（base `d80eed8d8` 由来） | 1124 |
| Phase 80 `up80b` | 1124 |
| Phase 80 `build/c80a` | 1124 |
| 本フェーズ `build/c81b` | **1124** |
| fork 標準 `up80c`（fork CPU、abecaf60） | 1380 |

指示書の「1120」は記録誤差と判断する（指示書自体が「1,376 は fork CPU 値ではない」と注記しており、1,124/1,120 も同種の桁ずれと推定）。**fork 値（1380）と混同していないこと**が本質で、上流ビルドとして整合している。

### 3.3 test-backend-ops（MUL_MAT、HTP0 + CPU の2バックエンド比較）

| 型 | 結果 |
| --- | --- |
| iq2_xs | **46/46 tests passed**（2/2 backends passed） |
| iq2_s | **46/46** |
| iq3_xxs | **46/46** |
| iq3_s | **52/52**（指示書の 48/48 より多い） |
| iq2_xxs（回帰） | **56/56** |

iq3_s が 52 なのは、#33861 が f32 活性の混合型ケースを増やしたため（iq2_xs の 53 件に対し、iq3_s だけ k=2304/4608、m=6170、m=63 の 6 件が多い）。1 件は unsupported のため skip（`Skipping` 行）。合否は全型 PASS。

### 3.4 恒等 probe（4型 x 9形状 x n=1,2,16,64 = 36 組）

`probe_identity`（本フェーズで新規作成、`iq2s-device-test/continuations/c81/probe_identity.cpp`）。恒等に近い重み（`W[r][i]=1 iff i%rows==r`）を対象型に量子化し、HTP0 の結果を「同じ量子化重みを `to_float` で戻したもの」の fp64 参照と比較する。

- **36 組のうち 34 組が完全一致（mismatch 0、max_rel=0）**。
- 不一致は 2 組のみ:

| 形状 | 型 | 結果 |
| --- | --- | --- |
| r=64 k=1024 n=1 | iq3_s | 64 値中 1 件（idx=5, got=0.124193631, ref=0.183362961, rel=0.05） |
| r=64 k=1024 n=2 | iq3_s | 128 値中 1 件（同上、同じ idx=5） |

**この 2 件は rebase 前のビルド（`llama.cpp-c79` build、base `d80eed8d8`）でも同一値で再現した**。したがって rebase や #33861 の影響ではなく、**PR が元から持つ形状依存の差**である（§6 の未確定に記載）。

- 再現性: 2 回実行で同値（決定的）。
- k 掃引: k=256/512/768/1280 では 0、k=1024 と k=2048 で n=1 のときだけ 1 件。n=16 では 0。
- 行数掃引: rows=8/16/32/96/128 では 0、rows=64 のときだけ出る（probe の重みが `rows` 依存で生成されるため、特定の量子化内容に依存する）。
- 量として 1 要素・rel=0.05（閾値ちょうど）であり、Phase 79 型のバッファオーバーラン（隣接破壊）とは挙動が違う。**原因は特定できていない**（推測で閉じない）。

## 4. 目標3: 27B 実機 A/B/A — BLOCKED（モデル不在）

標準モデル `Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf`（sha `16c98021`、9,259,510,912 B）が**見つからない**。

- PC: `D:`（全体、`/d/models` は inkling2 と qwen4 のみ）、`C:`、`Y:`、`Z:/ghq` を gguf 名・サイズ（>4 GiB / >8 GiB）で走査。27B の IQ2_S は 0 件。
- HF キャッシュ: Inkling-2 / Ternary-Bonsai-2-27B / Qwen4 のみ。27B-GSQ-RCO は無い。
- 端末: `/data/local/tmp`、`/sdcard`、`/storage` を走査。gguf は Haru-4B と Qwen4（2 分割）と zenz Q5_K_M のみ。**標準 27B は端末にも無い**。

このため A/B/A の splits 実測、TOKEN id `3404/3655/364/11` の一致確認は**実施できていない**。Phase 79 の「splits 262→73」も本フェーズでは再現していない。指示書の「splits は 73 を前提にしない」に従い、数値は出さない。

なお本フェーズの目標2・目標4 は合成重みで動くためモデル不要で実施できた。

## 5. 目標4: 混合型 fused MUL_MAT_NX の切り分け（発見あり）

### 5.1 コードで確定した前提

#33861 は融合可否を `htp_mm_nx_wtypes_compatible`（`htp-fusion.cpp`）で判定する:

- 型が同じなら可。
- 違う型は `htp_mm_hmx_lut_bytes(w0) == htp_mm_hmx_lut_bytes(w_in)` を要求（**タイルサイズ 2048 に丸めた後のバイト数**の比較）。

この規則で本 PR の 4 型の相性を計算すると:

| 型 | LUT raw | タイル丸め後 |
| --- | --- | --- |
| IQ2_XXS | 8512 | 10240 |
| IQ2_XS | 8480 | 10240 |
| IQ2_S | 16672 | **18432** |
| IQ3_XXS | 8352 | 10240 |
| IQ3_S | 16544 | **18432** |

**IQ2_S と IQ3_S だけが丸め後 18432 で一致し、混合融合の対象になる。** 他の組（IQ2_XS+IQ2_S 等）は 10240 対 18432 で弾かれる。

### 5.2 実機での切り分け（合成重み、モデル不要）

`probe_fused`（本フェーズ新規作成）: 同じ src1 を共有する 2 つの MUL_MAT とその加算（fuse が効く最小形）。`GGML_HEXAGON_OPFUSION` で融合を出し入れできる。

| 組合せ | 融合 ON (HTP0) | 融合 OFF (HTP0) | rebase 前 (ON) |
| --- | --- | --- | --- |
| iq2_s + iq3_s | **DSP 異常終了 `dspqueue_read failed: 0x0000002e`** | 正常（1024 値中 1 差分） | **正常**（同 1 差分） |
| iq2_xs + iq3_s | 正常（0 差分） | - | 正常 |
| iq2_s + iq2_s | 正常（2 差分） | - | - |
| iq3_s + iq3_s | 正常（1 差分） | - | - |
| iq2_xxs + iq3_xxs | 正常（46 差分、int8 参照差） | - | - |
| iq2_xxs + iq2_xs | 正常（45 差分、同上） | - | - |

- 失敗は `iq2_s + iq3_s` のみ。これは §5.1 の「唯一の混合融合可能ペア」と一致する。
- **rebase 前（#33861 無し）のビルドでは同じグラフが正常終了する。** つまり本クラッシュは #33861 と PR の組合せで初めて出る。
- 形状を変えても全滅（m=16/64/256/512、k=1024、n=1/8/16 すべて `0x2e`）。
- ホスト側のスタック: `flush_pending` -> `dspqueue_read failed` -> `ggml_abort`。DSP 側の異常がホストに返ってきている。

### 5.3 機構（コード上の見立て）

- HTP 側は融合した 1 op に対して **LUT を 1 個だけ** 初期化する（`hvx_mm_lut_init(base, &L, src0->type)`、`matmul-hvx.c` L1919/2072）。HMX 経路も `kparams->vtcm_wtype` が単一値（`src0->type` 由来）。
- 各重みの vec_dot は `sw->type` ごとに選ぶ（同 L2364 のループ）。
- したがって「重みごとに grid 表が違う」混合型では、2 個目の重みが 1 個目の表で解釈され、範囲外参照になる。
- IQ2_S は 1024 エントリの grid、IQ3_S は 512 エントリの grid で、**内容が違う**。なのに `htp_mm_hmx_lut_bytes` は丸め後のバイト数しか比べないため（16672 と 16544 がともに 18432）適合と判定される。
- つまり **#33861 の互換判定が「大きさ」しか見ておらず「中身」を見ていない**。本 PR の 4 型が、この判定を実際に踏む最初の組を提供してしまった。

修正案（実装・検証は次フェーズ。本フェーズでは入れていない）:
`htp_mm_nx_wtypes_compatible` の比較を、丸め後の `htp_mm_hmx_lut_bytes` ではなく **生の LUT サイズ（または LUT 種別そのもの）** に変える。IQ2_S(16672) != IQ3_S(16544) となり、混合融合が成立しなくなる。

## 6. やっていないこと / 確定していないこと

- 目標3（27B A/B/A、TOKEN id、splits）: モデル不在で**未実施**。
- §3.4 の iq3_s 1 要素差: rebase 前から存在することは確定、**原因は未特定**。精度（fp16 d の丸め・累積順）か、GEMV 経路の 32k ブロック境界のどちらかを切り分けていない。
- §5 のクラッシュ: 再現と切り分け（融合 ON/OFF、rebase 前後、形状掃引）は済んだが、**DSP 側の正確な障害箇所は未特定**（§5.3 はコード読解からの見立て）。
- 27B の graph が実際にこの混合融合を踏むかは**未確認**（モデルが必要）。踏む場合、27B 載せ替えで即クラッシュする。踏まない場合は無害。
- 速度測定はしていない（指示どおり）。
- IQ4_XS 対応、NGL 掃引、32x4 カーネル、graph fusion 移植は未着手。

## 7. push とブランチ

- `codex/c81-rebase`: 本報告書とスクリプト・probe のソースを載せて push（docs/スクリプトのみの範囲）。
- **`hexagon-iq-tiled` への force-push は見送った。** 指示書の「検証PASS後に push」「失敗したら旧ブランチのまま報告」に従う。目標2は通ったが、目標3が未実施・目標4が投稿を塞ぐ欠陥を示したため、「いつでも投稿できる状態」が成立していないと判断した。
- rebase 済みの 5 コミットは `codex/c81-rebase` に存在する（`3eb1e3983` / `2aa1ab90a` / `6a0f89a49` / `78a2c80e5` / `5ef96e3ec`）。旧 tip は `refs/deleted/hexagon-iq-tiled-old`。
- fork の remote は 10 本: `master` / `codex/c74-upstream` / `codex/c79-act-row` / `codex/c80-speed`（Phase 80 の docs のみ）/ `codex/c81-rebase`（本件）/ `codex/qwen4-poc` / `codex/c61-inkling2` / `zenz/hexagon-rpc-fix` / `zenz/hexagon-skel-option` / `hexagon-iq-tiled`（`976f09094` のまま）。

## 8. 終了状態

| 項目 | 状態 |
| --- | --- |
| 標準 hash（`8259e4b0` / `ede05813`） | **未確認**（27B モデルが無いため run していない） |
| fork 標準 4 lib | 開始時・終了時とも無変更（§1 の 4 値） |
| プロセス 0 | 全 run 後に確認。孤児なし |
| 前面アプリ停止 | 0（kill していない） |
| 再起動 | なし（端末 uptime は 14 日台のまま） |
| メイン worktree 9 ファイル | 無傷（`git status` で同じ 9 件） |
| 空き容量 | D: 828 GiB |
| push | `codex/c81-rebase` の 1 回のみ |
| ゲート | 全 adb を `gate.sh with --project 27b` 経由。`status` は lock free、acquire/release の対のみ |

## 9. 次フェーズの候補

1. **§5 の修正**（`htp_mm_nx_wtypes_compatible` を生サイズ比較へ）。本 PR の投稿前提。squash 済み 5 コミットに 1 行追加でよく、修正後の再検証は本フェーズの probe と test-backend-ops をそのまま再利用できる。
2. 27B モデルの置き場を決めて目標3を実施（標準モデルが無いと 27B 系はすべて止まる）。
3. §3.4 の iq3_s 1 要素差の原因切り分け（GEMV 経路の n=1/2、k=1024/2048 に限る）。
4. 上流 #33828 の返信監視（本フェーズは未確認）。
