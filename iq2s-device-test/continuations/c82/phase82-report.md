# Phase 82（Upstream Lane）: 混合型融合チェックの修正と再検証

作業日: 2026-12-13。作業場所: 新規 worktree `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c82`（branch `codex/c82-fusionfix`）。
基準: 上流 `ggml-org/llama.cpp` master `a9d9b7e28`（Phase 81 と同じ）。
fork: `yuubinnkyoku/llama.cpp`。

## 0. 結論

- 目標1: `htp_mm_nx_wtypes_compatible` を含む**融合ゲート3箇所**を、タイル丸め後の LUT バイト数から**丸め前の LUT ペイロード長**の比較に変えた。5 型すべてのペイロード長が異なるため、**IQ 系の混合融合は成立しなくなる**（安全側の過剰拒否）。
- 目標2: **全 PASS**。`iq2_s+iq3_s` は融合されず、クラッシュせず、融合 OFF とビット一致（§3.2）。同型 5 組は引き続き融合。tbo は 5 型とも Phase 81 と同値（§3.3）、恒等 probe は 36 組中 34 完全一致 + 既知 2 件（§3.4）。
- 目標3: `hexagon-iq-tiled` を **6 コミット `e79ceba83`** へ force-push した（§4）。
- 目標0（fork 標準 4 lib の sha 再確認）は、参照先が空になっていて**実施できなかった**（§5）。
- 既知の未解決: iq3_s の 1 要素差（Phase 81 から継承）、27B 実機（モデル不在）。

## 1. 目標0: fork 標準 4 lib の sha256

**本フェーズでは確認できなかった。** 参照先の `llama.cpp-c80/libs/up80c/` が空になっており（§5）、
下記は Phase 81 時点の確認値である。本フェーズは fork 標準 lib を使う操作をしていない。

| lib | sha256（先頭8、Phase 81 の値） | 期待 |
| --- | --- | --- |
| libggml-base.so | d950aa96 | d950aa96 |
| libggml-cpu.so | abecaf60 | abecaf60 |
| libggml-hexagon.so | c9dadbde | c9dadbde |
| libggml-htp-v81.so | cdc628a9 | cdc628a9 |

## 2. 目標1: 修正

### 2.1 型ペア表（LUT サイズと融合可否）

定義（`htp-tensor.h`）: `GRID_STRIDE = GRID_BYTES + GRID_SKEW`、`GRID_REGION = GRID_COPIES * GRID_STRIDE`、
`GRID_OFF = NIBBLE + LANE`（IQ2 系）または `LANE`（IQ3 系）。

| 型 | GRID_OFF | GRID_REGION | raw（丸め前） | 128 丸め | 2048 丸め（旧比較） |
| --- | --- | --- | --- | --- | --- |
| IQ2_XXS | 256 | 8256 | **8512** | 8576 | 10240 |
| IQ2_XS | 256 | 8224 | **8480** | 8576 | 10240 |
| IQ2_S | 256 | 16416 | **16672** | 16768 | 18432 |
| IQ3_XXS | 128 | 8224 | **8352** | 8448 | 10240 |
| IQ3_S | 128 | 16416 | **16544** | 16640 | 18432 |

- ① 旧比較（2048 丸め）が許す異型ペア: `IQ2_XXS+IQ2_XS`、`IQ2_XXS+IQ3_XXS`、`IQ2_XS+IQ3_XXS`、`IQ2_S+IQ3_S` の 4 組。
- ② 新比較（raw）で新たに弾かれるペア: 上記 4 組すべて。
- ③ 上流既存型のみのペアで挙動が変わるもの: **0 件**。旧 base `d80eed8d8` で LUT を持つ型は IQ2_XXS だけで（`htp_mm_hmx_lut_bytes` が `wtype == HTP_TYPE_IQ2_XXS` のみ非ゼロ、LUT 初期化も `hvx_mm_iq2xxs_lut_init` のみ）、対になる型が存在しない。

### 2.2 修正内容

`htp_mm_hmx_lut_bytes` は VTCM レイアウト用に 2048 バイトへ丸めた値を返す。この丸めが型間の差を消していた。
丸め前のペイロード長を返す `htp_mm_hmx_lut_bytes_raw` を追加し、**融合の可否を決める 3 箇所**をそちらに切り替えた。

| 箇所 | 関数 | 役割 |
| --- | --- | --- |
| `htp-fusion.cpp` L294 | `htp_mm_nx_wtypes_compatible` | 既存 NX へ重みを追加してよいか |
| `htp-fusion.cpp` L847 | `htp_fusion_can_stack` | 2 つの MUL_MAT を NX にまとめてよいか |
| `htp-kparams.cpp` L6233/L6258 | `htp_kparams_solve_mm_node` | 混合型 NX のカーネルパラメータを確定してよいか |

3 箇所とも必要だった。2 個の MUL_MAT から NX を作る経路は `htp_fusion_can_stack` が先に判定するため、
`htp_mm_nx_wtypes_compatible` だけを直しても探索用のグラフは融合されたままになる。

`htp_mm_hmx_lut_bytes` 自体は VTCM 確保用に残した。raw からの再計算は 5 型すべてで旧値と一致する
（8512/8480/16672/8352/16544 を 2048 で丸めると 10240/10240/18432/10240/18432）。

### 2.3 コミット

`e79ceba83` `hexagon: compare raw LUT sizes in mixed-type fusion check`（6 番目）。

- 5 コミット（`3eb1e3983` / `2aa1ab90a` / `6a0f89a49` / `78a2c80e5` / `5ef96e3ec`）は変更していない。
- 差分: 3 ファイル +16/−10。

## 3. 目標2: 検証

### 3.1 ビルド

§9.1 レシピ（SDK 同梱 CMake 3.28.3 / NDK 29.0.14206865 / `ANDROID_ABI=arm64-v8a` / `ANDROID_PLATFORM=android-28` /
`GGML_HEXAGON=ON` / `GGML_OPENMP=OFF` / `GGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm` / `PREBUILT_LIB_DIR=toolv19_v81`）。
`build/c82`。ビルド対象は `test-backend-ops` と `ggml/src/ggml-hexagon/CMakeFiles/htp-v81`。

- sdot カウント: **1124**（Phase 81 で確定した上流ビルドの再現値。fork CPU の 1380 ではない）。
- 生成物:

| ファイル | sha256 |
| --- | --- |
| libggml-base.so | `0d5c9d44dd5a34d5d384d6f08d11896726082c979f201182ba5acf2d5a82662b` |
| libggml-cpu.so | `78fa7547807a616b98d9188d82a2313439c71196af6ceca7ccbae99533281fd4` |
| libggml-hexagon.so | `adc482cec430eccbba15ce40213cc02cc54440e4b684b028ec10747a3734fbc0` |
| libggml-htp-v81.so | `3837f2f576675a5f7fb8c043c6d4e90b68d3159ba0adf16fb00773036a9cd4f9` |
| probe_fused | `1e624bbb3d41b8fa5bf586a2a005bf6af51d991b5eeba616679bd155903ce16c` |
| probe_identity | `bf3c9cb1a98e536ea32a3a3056253b7cb9a3651f489ee8bbd654861406276f4d` |
| test-backend-ops | `1cca7c304c1a18e27eac5f868c4a5a21b50d8ed6789d6f676577954cfd7a2313` |

### 3.2 `probe_fused` 行列

`probe_fused` は同じ src1 を共有する 2 つの MUL_MAT と加算（融合が効く最小形）。`GGML_HEXAGON_OPFUSION=1/0` で
融合を出し入れし、`GGML_HEXAGON_VERBOSE=1` の `execute-op` 行で実際に `MUL_MAT_NX` が走ったかを数えた。
`out_hash` は出力の FNV-1a（順序依存）で、ON と OFF のビット一致を見るために追加した。

| 組合せ | ON: MUL_MAT_NX 数 | OFF: NX 数 | ON/OFF ハッシュ | ON の差分（max_rel） | dspqueue |
| --- | --- | --- | --- | --- | --- |
| iq2_s + iq3_s | 0 | 0 | 一致 | 1（0.062） | なし |
| iq2_xxs + iq2_xs | 0 | 0 | 一致 | 45（0.47） | なし |
| iq2_xxs + iq3_xxs | 0 | 0 | 一致 | 46（0.326） | なし |
| iq2_xs + iq3_xxs | 0 | 0 | 一致 | 0 | なし |
| iq2_xs + iq3_s | 0 | 0 | 一致 | 0 | なし |
| iq2_xs + iq2_s | 0 | 0 | 一致 | 3（0.091） | なし |
| iq2_s + iq2_s | 1 | 0 | 一致 | 2（0.102） | なし |
| iq3_s + iq3_s | 1 | 0 | 一致 | 1（0.096） | なし |
| iq3_xxs + iq3_xxs | 1 | 0 | 一致 | 2（0.099） | なし |
| iq2_xs + iq2_xs | 1 | 0 | 一致 | 3（0.101） | なし |
| iq2_xxs + iq2_xxs | 1 | 0 | 一致 | 87（0.634） | なし |

- **`iq2_s + iq3_s` は融合されず、クラッシュもしない。** ON の出力は OFF（非融合）とビット一致し、差分は Phase 81 の融合 OFF と同じ 1 件。
- 旧比較で融合していた残り 3 組（`iq2_xxs+iq2_xs`、`iq2_xxs+iq3_xxs`、`iq2_xs+iq3_xxs`）も融合されなくなった。
  このうち 45/46 差分の 2 組は、**ON と OFF がビット一致**している。差分は非融合経路でも同じ値であり、融合のせいではない（fp32 参照との差の原因は特定していない）。
- 同型 5 組は引き続き `MUL_MAT_NX` が 1 個走る（融合は無傷）。同型の ON/OFF もビット一致した。

`iq2_s+iq3_s` の形状掃引（k=1024、m=16/64/256/512、n=1/8/16/64）でも `dspqueue` エラーと `Aborted` は 0 件。

| m | n | 値数 | 差分（max_rel） |
| --- | --- | --- | --- |
| 16 | 1 | 16 | 0 |
| 64 | 8 | 512 | 5（0.12） |
| 256 | 1 | 256 | 10（0.437） |
| 512 | 16 | 8192 | 45（0.18） |
| 64 | 64 | 4096 | 35（0.159） |

### 3.3 test-backend-ops

`-o MUL_MAT -b HTP0 -p 'type_a=<t>,'`（HTP0 + CPU の 2 バックエンド比較）。

| 型 | 結果 |
| --- | --- |
| iq2_xs | 46/46 tests passed（2/2 backends） |
| iq2_s | 46/46 |
| iq3_xxs | 46/46 |
| iq3_s | 52/52 |
| iq2_xxs | 56/56 |

Phase 81 と同値。`iq3_s` が 52 なのは #33861 が f32 活性の混合ケースを増やしたため。

### 3.4 恒等 probe 36 組

`probe_identity`（Phase 81 と同一）を 9 形状 x n=1/2/16/64 の 36 組で実行した。

- **GRAND_TOTAL_MISMATCH = 2**。34 組が完全一致（mismatch 0、max_rel 0）。
- 不一致は Phase 81 と同じ 2 組だけ: `r=64 k=1024 n=1` と `n=2` の iq3_s 1 要素（max_rel 0.05）。
- 型別（r=64 k=1024 n=1）: iq2_xs / iq2_s / iq3_xxs は 0、iq3_s のみ 64 値中 1。
- 同じ形状・同じ値で再現した。既存差であり、本修正の影響ではない。

### 3.5 型ペア表の「修正後」列

| ペア | 旧（2048 丸め） | 新（raw） | 実測（修正後） |
| --- | --- | --- | --- |
| iq2_s + iq3_s | 融合 | 拒否 | 拒否・クラッシュなし（ON/OFF 一致） |
| iq2_xxs + iq2_xs | 融合 | 拒否 | 拒否（ON/OFF 一致） |
| iq2_xxs + iq3_xxs | 融合 | 拒否 | 拒否（ON/OFF 一致） |
| iq2_xs + iq3_xxs | 融合 | 拒否 | 拒否（ON/OFF 一致） |
| iq2_xs + iq3_s | 拒否 | 拒否 | 拒否 |
| iq2_xs + iq2_s | 拒否 | 拒否 | 拒否 |
| 同型 5 組 | 融合 | 融合 | 融合（`MUL_MAT_NX` 1 個） |

### 3.6 試行ログ（無効 run の記録）

最初の試行（03:05 より前、waiter pid 35908 が 02:52:37 に取得）は、**adb がデバイスを見失っていた**
（`device '192.168.55.15:5555' not found`。ping は 3/3 応答）。全項目が空出力になり、スクリプトの最終 `echo` が
exit 0 を返したため、**この run は無効として破棄した**。

2 回目の試行の前に、スクリプトへ `adb connect` + `get-state` 待ちの preflight を追加し、取得できない場合は
`exit 90` で落ちるようにした。2 回目（pid 61510、03:05:24 取得 - 04:14:35 解放）が本報告の全結果である。

### 3.7 ゲート記録

`/d/npu-gate/audit.log` の該当行:

```
[2026-12-13 03:05:24] ACQUIRE project=27b pid=61510 ownerid=61510.1797098168
[2026-12-13 04:14:35] RELEASE project=27b pid=61510
```

run 終了直後（04:17:21）の `gate status` は、次の利用者（inkling2-hexagon、04:14:36 取得）が保持していた。
自プロジェクトの保持は上記の 1 区間のみで、exit 74 (GATE_LOST) は出ていない。

## 4. 目標3: force-push

目標2 が全 PASS したため、6 コミットの `e79ceba83` を `hexagon-iq-tiled` へ force-push した。

- 旧 tip: `976f09094`（Phase 81 で `refs/deleted/hexagon-iq-tiled-old` に退避済み）
- 新 tip: `e79ceba83`
- コマンド: `git push --force-with-lease origin e79ceba83:hexagon-iq-tiled`
- 結果: `+ 976f09094...e79ceba83 ... (forced update)`
- `git ls-remote origin hexagon-iq-tiled` が `e79ceba836d799bbb2042bd65746f3120b54fdfe` を返すことを確認。

コミット構成（6 個、すべて上流 `a9d9b7e28` の上。5 個の件名は変更なし）:

| # | sha | 件名 |
| --- | --- | --- |
| 1 | `3eb1e3983` | hexagon: add tiled matmul for IQ2_XS |
| 2 | `2aa1ab90a` | hexagon: add tiled matmul for IQ2_S |
| 3 | `6a0f89a49` | hexagon: add tiled matmul for IQ3_XXS |
| 4 | `78a2c80e5` | hexagon: add tiled matmul for IQ3_S |
| 5 | `5ef96e3ec` | hexagon: document the IQ2/IQ3 tiled weight layouts |
| 6 | `e79ceba83` | hexagon: compare raw LUT sizes in mixed-type fusion check |

差分: `git diff a9d9b7e28...e79ceba83` = **22 ファイル +2067/−29**。5 コミット時点は 21 ファイル +2057/−25 で、
修正が `htp-fusion.cpp` を新たに触るため 1 ファイル増えた。挿入・削除が +16/−10 より少ないのは、
修正が 5 コミット時点で追加した行の一部を置き換えるため（合成差分では相殺される）。

作業ブランチ `codex/c82-fusionfix`（報告書・probe ソース・実行スクリプト）も push した。

## 5. fork 標準 4 lib の run 前後検証

**実施できなかった。** 参照先の `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c80/libs/up80c/` は空になっており
（ディレクトリの mtime は 2026-12-13 01:27、本フェーズの作業開始前）、`libggml-hexagon.so` をディスク全体で
探しても `c9dadbde` のコピーは見つからなかった。

- 本フェーズは fork 標準 lib を**使う操作をしていない**（27B 実機はモデル不在で未実施、probe/tbo は `build/c82` の自前ビルド）。
- したがって「変更していないこと」の証明はできないが、変更し得る操作もしていない。参照セットの所在は所有者に確認が必要。

## 6. やっていないこと / 確定していないこと

- 目標0（fork 標準 4 lib の sha256 再確認）: 参照先 `llama.cpp-c80/libs/up80c/` が空で**未実施**（§5）。
- 27B 実機（A/B/A・splits・TOKEN id）: 標準モデル `Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf`（`16c98021`）が PC・端末に無いため**未実施**（Phase 81 から継承）。
- PR 投稿: 所有者手動のまま。本フェーズは投稿可能状態を作るだけ。
- iq3_s の 1 要素差の原因調査: 未実施（既存差・Phase 81 から継承）。
- LUT 種別（grid 同一性）比較への精密化: 実装せず。raw サイズ比較は「サイズが違えば弾く」だけなので、同じ raw サイズで grid 内容が違う型の組が将来増えた場合は再発し得る。follow-up 候補として記録する。
- 最初の試行（adb 不達）は無効として破棄した（§3.6）。
