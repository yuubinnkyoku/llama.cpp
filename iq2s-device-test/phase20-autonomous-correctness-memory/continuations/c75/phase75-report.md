# Phase 75 - 上流 IQ2_XS スパイクと PR 下準備

**このブランチ `codex/c75-iq2xs-spike` は上流 master 上のスパイクであり、fork 標準候補ではない。**
fork 標準（CPU `abecaf60` / skel `cdc628a9` / hexagon `c9dadbde` / base `d950aa96` / hash `8259e4b0`）は
本フェーズで一切変更していない。端末上のスパイク lib は独立ディレクトリ（`libs/up75`、`libs/up75x2`）に置き、
各測定の前後で標準セットの hash を検証して復元した。

| 項目 | 値 |
| --- | --- |
| 実施日 | 2026-12-05 16:14 - 2026-12-06 01:20 |
| 作業 worktree | `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c75` |
| ブランチ | `codex/c75-iq2xs-spike` |
| 基準 | 上流 `ggml-org/llama.cpp` master `a105b1924`（2026-12-05 fetch 時点の先端） |
| 実装コミット | `ead4d08dc`（IQ2_XS tiled matmul）、`791739651`（scale lane 修正） |
| 対応型 | **IQ2_XS の 1 型のみ**（残り 3 型は見積りのみ） |
| ビルドゲート | **PASS**（ggml-cpu / ggml-hexagon / htp-v81、dotprod ガード作動） |
| test-backend-ops | **46/46 PASS**（iq2_xs） |
| 27B argmax | **4/4 一致**（HTP オフロード vs CPU フォールバック） |
| 測定ペアの妥当性 | **比較不適**（swap 2.8 GB/run、base は cap が 25% 低下）。splits のみ確定値 |

---

## §0 安全と前提の遵守

| 制約 | 状態 |
| --- | --- |
| 全実機操作 | NPU ゲート経由（`gate.sh with --project 27b`）。1 測定 = 1 スクリプト |
| fork 標準 4 lib | 未変更。各 run の前後で `P75E_RESTORED` により cpu `abecaf60` / skel `cdc628a9` / hex `c9dadbde` / base `d950aa96` を確認 |
| 他プロジェクトの lib セット | 未変更（`libs/up63` 等はそのまま） |
| モデル | 標準 `Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf`、9,259,510,912 B、sha256 `16c9802111aa9ef3acde465188d6d601f8db128ee3d828ad983a5caca4135ecb` |
| メイン worktree の未コミット 9 ファイル | 不変（`2717a9293` のまま） |
| master への直接コミット | なし |

補足: 本フェーズの測定経路（`p53_run.sh` / `run_split53.sh`）に `WANT_MODEL_BYTES` のピンは
実装されていなかった。代わりにモデルのサイズと sha256 を実測して標準と一致することを確認した。
次フェーズでピンを入れるならこの 2 値をそのまま使える。

---

## §1 結果の要約

| 目標 | 結果 |
| --- | --- |
| IQ2_XS を 2.0 流儀で実装 | 完了。env ゲートなし、既定で HTP に載る |
| test-backend-ops | 46/46 PASS |
| 全要素の正しさ | 32x256 の恒等行列テストで **0/8192 不一致**（一様・変化の両方） |
| 27B の argmax | base と spike で **4/4 一致**（3404 / 3655 / 364 / 11） |
| splits | **262 -> 246**（16 減、確定値） |
| prefill / decode | 97.4 s / 3.63 s（spike）、115.9 s / 4.54 s（base）。ただし比較不適（§5） |
| issue 草案 | 作成済み（§8）。投稿は未実施 |

---

## §2 実装

### §2.1 触った層（2.0 パイプラインの 8 箇所）

| 層 | ファイル | 追加行 |
| --- | --- | --- |
| 型の identity | `ggml-hexagon.cpp`（`HTP_TYPE_IQ2_XS` の static_assert） | 2 |
| 型テーブル | `htp/htp-ops.h`（`HTP_TYPE_IQ2_XS = 17`） | 1 |
| タイル形状 | `htp/htp-tensor.h`（296 B タイル、スクラッチ、padded 640、行サイズ） | 16 |
| repack | `htp-repack.cpp` / `.h`（損失なしの往復、tiled 型リスト、行サイズ） | 48 |
| kparams | `htp-kparams.cpp`（matmul 型チェック 2 箇所） | 2 |
| LUT | `htp/iq2xs-tables.h`（生成物 1152 B）、`htp/gen-iq2xs-tables.py` | 86 + 98 |
| VTCM 配置 | `htp/matmul-ops.c` / `.h`（nibble 128 B + lane offset 128 B + grid 8 コピー） | 36 |
| デコード | `htp/matmul-internal.h`（gather、scales、d、decode 再利用） | 105 |
| HVX カーネル | `htp/hvx-mm-kernels-tiled.h`（32x1 / 32x2 vec-dot） | 109 |
| HMX 経路 | `htp/hmx-mm-f16-kernels.h`、`htp/matmul-hmx-f16.c`（f16 dequant タスク） | 65 |
| dispatch | `htp/matmul-hvx.c`（4 箇所の LUT 初期化 + 型登録） | 13 |
| テスト | `tests/test-backend-ops.cpp`（tile-aligned 形状のリストに追加） | 4 |
| 文書 | `docs/backend/snapdragon/developer.md` | 5 |

実装本体は 15 ファイル・約 480 行（生成物とスクリプトを除く）。

### §2.2 タイルレイアウト（296 B）

| 範囲 | 内容 |
| --- | --- |
| 0..255 | 行 `r` の `qs[4*kt .. 4*kt+3]` を `8*r` に。各 halfword = 9 bit グリッド index + 7 bit sign index |
| 256..263 | super-block の tile `j` に属する 4 行分の fp16 `d`（`row/4 == kt_local`） |
| 264..295 | 行 `r` の `scales[kt]` を `264 + r` に（低 nibble = k 0..15、高 nibble = k 16..31） |

d を 4 行ずつ 8 タイルへ分散するのは IQ2_XXS と同じ。scales を 1 バイト/行で持つ点だけが IQ2_XXS と違う。

### §2.3 発見した不具合（scale lane）

初回実装は scales を「`tile+256` の 128 B ロード -> byte 展開 -> halfword シャッフル -> 回転」で
組んでいた。この経路は 32 バイトの scale を **偶数ワード lane に 16 個だけ**置き、奇数 lane は 1 に落ちる。
結果、行番号が奇数の行が `2*0+1 = 1` 倍で計算されていた。症状は probe の比率出力で
「8 行ごとに 0.25 / 0.12 倍」として現れた（正しい行は 1.00）。

修正は 8 B の d スライスを回転で追い出し、byte -> halfword -> word と 2 回 unpack して
ワード lane `r` にスケールバイト `r` を置くだけ（`791739651`）。

### §2.4 検証用 probe

| probe | 内容 | 結果 |
| --- | --- | --- |
| `p75_iq2xs_probe.cpp` | 制御した 32x256 ブロック + 全 1 活性で行ごとの比率 | 修正前の切り分けに使用 |
| `p75_iq2xs_matrix.cpp` | A(32x256) x 恒等行列(256x256) で **全 8192 要素** を `to_float` 参照と比較 | 一様・変化とも 0 不一致 |

恒等行列 probe が決定的だった。行 5・7 だけが 3.0 倍 / 5.5 倍になる理由は、
比率では説明できず、要素単位の比較で「scale lane の取り違え」と確定した。

---

## §3 ビルドゲート

§9.1 レシピ（SDK 付属 CMake 3.28.3 / `HEXAGON_SDK_ROOT` / `HEXAGON_TOOLS_ROOT` 19.0.07 /
`PREBUILT_LIB_DIR=toolv19_v81` / NDK 29.0.14206865 / `GGML_OPENMP=OFF` /
`GGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm` / `GGML_CPU_REPACK=ON`）で 3 ターゲットをビルド。

| ビルドディレクトリ | 内容 | 3 ターゲット |
| --- | --- | --- |
| `build/c75-base` | 上流 master（IQ2_XS 経路なし） | `BUILD_EXIT=0` |
| `build/c75-spike` | 本ブランチ（IQ2_XS あり、修正後） | `BUILD_EXIT=0` |
| `build/c75-nodot` | 負制御（`armv8-a`） | ビルド成功、ガードが拒否 |

### §3.1 dotprod ガード

`p75_dotprod_guard.sh` は Phase 64 の 3 アサート（CMakeCache の arch、sdot の存在、sdot 数の一致）を bash に移植したもの。

| ビルド | `GGML_CPU_ARM_ARCH` | sdot | 判定 |
| --- | --- | --- | --- |
| `c75-base` | `armv8.6-a+dotprod+i8mm` | **1120** | PASS（期待値 1376 と差 -> WARN） |
| `c75-spike` | `armv8.6-a+dotprod+i8mm` | **1120** | PASS（同上） |
| `c75-nodot` | `armv8-a` | **0** | **FAIL / exit 1**（`GGML_CPU_ARM_ARCH did not take`） |

期待値 1376 は Phase 64 の **fork CPU ソース**に対する値で、上流 master の CPU 実装は sdot サイトが
少ない（1120）。ガードの本質（dotprod 無しのビルドを拒否する）は負制御で作動を確認した。
base と spike が同じ 1120 であることは、IQ2_XS 追加が CPU 側に影響していないことの傍証でもある。

### §3.2 lib の hash（ビルドディレクトリ依存）

| セット | base | cpu | hexagon | htp-v81 |
| --- | --- | --- | --- | --- |
| `libs/up75`（master） | `d6a9bbcc` | `5080e2d9` | `7f769f7a` | `4ca04f75` |
| `libs/up75x2`（spike+修正） | `095a1571` | `6f0b2fe6` | `a406d390` | `3cf2a2dc` |

ビルドパスは `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c75/build/c75-spike`。
`libggml-hexagon.so` の hash はビルドディレクトリに依存するため、上表のパスとセット名を記録として残す。

---

## §4 test-backend-ops（正しさの証跡）

```
adb shell "cd /data/local/tmp/c46-27b && LD_LIBRARY_PATH=.../up75x2 ADSP_LIBRARY_PATH=.../up75x2 \
  GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_NHVX=8 ./tbo75/test-backend-ops test -o MUL_MAT -p iq2_xs"
...
  46/46 tests passed
  Backend HTP0:0: OK
2/2 backends passed
TBO_RC=0
```

`bs=[3,2], nr=[2,1]` の 5 ケースだけ `not supported`（ブロードキャスト形状）。これは IQ2_XXS と同じ扱いで、
27B の経路には現れない。修正前は同じコマンドが 53 ケース中 48 行 FAIL、NaN 多数だった。

姉妹型の回帰確認: 同じ lib セットで `-p iq2_xxs` を回すと **56/56 PASS**。
`iq2xxs_decode_expand` の引数追加と LUT 初期化の型分岐は IQ2_XXS を壊していない。

---

## §5 実機測定（27B、NGL 44、128 prompt tokens、4 forwards）

同一手順（`p75_evid.sh` -> `p53_run.sh`）で 2 ラン。lib だけ差し替え、標準セットは前後で検証・復元。

| 項目 | base（master） | spike（IQ2_XS） |
| --- | --- | --- |
| run dir | `20261206-005054-30956` | `20261206-005334-16080` |
| splits | **262** | **246** |
| prefill 128 tok | 115,896 ms | 97,428 ms |
| decode 4 fwd | 4,542 ms | 3,627 ms |
| load | 2,987 ms | 4,263 ms |
| cap0 開始->終了 | 2,227,200 -> 1,670,400 | 1,670,400 -> 1,670,400 |
| MemAvailable 前/後 (kB) | 6,589,452 / 10,211,112 | 10,215,892 / 10,908,804 |
| swap-out (pages) | **693,413（2.84 GB）** | **684,187（2.80 GB）** |
| TOKEN id | 3404 / 3655 / 364 / 11 | 3404 / 3655 / 364 / 11 |

### §5.1 妥当性の判定（正直な結論）

- **swap ガード**: 両ランとも 1 GB/run の上限を大きく超える（2.8 GB）。仕様どおり **比較不使用**。
- **cap 一致**: base は実行中に CPU cap が 25% 落ちた。spike は安定。同一条件ではない。
- **ノイズ**: 今夜の base の prefill は 100.5 s（19:57 ラン）と 115.9 s（今回）で **約 15% の開き**がある。
  今回の「16% 改善」はこのラン間変動と同じ大きさで、IQ2_XS の寄与として分離できない。

したがって確定したデータポイントは **splits 262 -> 246（16 減）だけ**である。
prefill / decode の差は方向としては改善（しかも spike は CPU cap が低い条件で速い）だが、
比較級の証拠にはならない。次フェーズで冷えた端末・cap 一致・3 反復の A/B を取る必要がある。

同夜の参考値（修正前カーネル、19:57/19:59）: base prefill 100,545 ms、spike 103,919 ms、
decode 4,854 ms / 7,334 ms。カーネルが壊れていても時間はほぼ同じで、演算量が同じことと整合する。

### §5.2 Phase 63（2026-11-25、上流 master）との対比

| 項目 | Phase 63 | 今回 base | 差 |
| --- | --- | --- | --- |
| splits | 262 | 262 | 同じ（IQ2_XXS / Q2_K は既に HTP。増減なし） |
| prefill 128 | 105,291.80 ms | 115,896 ms | +10% |
| decode | 2,843.40 ms/token | 1,135.6 ms/token（4,542 ms / 4 fwd） | -60% |
| swap-out | 100,720 pages（412 MB） | 693,413 pages（2.84 GB） | 7 倍 |

読み方:

- **splits は 262 のまま**。上流が Phase 63 以降に取り込んだ IQ2_XXS / Q2_K の改善は
  分割数を変えない（どちらも既に HTP 側）。IQ2_XS を足して初めて 246 に減る。
- decode の改善は大きいが、Phase 63 以降に master へ入った IQ2_XXS gather（#33407）等の
  効果と、今夜の熱・swap 状態を分離できない。**この 2 列だけで上流の進歩を主張しない。**
- むしろ重要なのは swap の 7 倍差で、Phase 63 は 412 MB のクリーンな状態で測れていた。
  今夜の端末は常駐アプリで 12 GB 使用済み、root 無しで drop_caches も不可。
  **次の比較級測定は、この常駐状態を下げたうえで実施する必要がある。**

---

## §6 工数実感

| 項目 | 実測 |
| --- | --- |
| 着手から初回 3 ターゲットビルド成功まで | 16:14 -> 17:33（約 1 時間 20 分。うちレシピ移植と HTP の外部プロジェクト事前 configure が大半） |
| 初回の「動くが値が違う」カーネルまで | 17:33 -> 18:22（probe 2 種を書き、layout / sign / scale を順に切り分け） |
| 最初の 27B 測定（壊れたカーネル） | 19:57 / 19:59 |
| scale lane の特定と修正 | 翌 00:00 -> 01:00（恒等行列 probe を追加してからは一気に確定） |
| 実装本体 | 15 ファイル・約 480 行 + 生成物（98 行の generator、1152 B の table） |

### §6.1 学習コストが高かった順

1. **VTCM LUT の配置**: nibble テーブル 128 B、lane offset 128 B、grid の 8 コピー（1024 B + skew 4 B）。
   gather のオフセット単位（byte）とコピー stride の関係は、IQ2_XXS の実装を読まないと分からない。
2. **タイル内の d の分散**: d は行ではなく `row/4 == kt_local` で 8 タイルに散る。ここを間違えると
   d が 1/8 の行が出る。
3. **scale の持ち方**: IQ2_XXS は sign/scale を同じ 32 bit に詰めるが、IQ2_XS は scale が別配列。
   decode 関数を共有したまま scale だけ差し替える設計が、今回のバグの温床になった。

### §6.2 #31954 テンプレートの有用度

- **そのまま使えた**: repack の枠組み（`repack_kquant_to_tiled_grid`）、dispatch の型登録、
  HMX の dequant タスク骨格、test-backend-ops の tile-aligned 形状リスト。ここは写経で済む。
- **自分で設計した**: 296 B タイルのフィールド配置、512 エントリ grid の LUT 生成、
  HVX 32x1/32x2 のカーネル本体。
- 結果として「1 型あたりの新規設計はタイル + LUT + カーネル」に絞られ、残り 3 型の見積りが立つ。

---

## §7 残り 3 型の工数見積り

ブロック定義（`ggml-common.h` 実測）に基づく。

| 型 | ブロック | グリッド | 追加で必要なこと | 見積り（IQ2_XS = 1.0） |
| --- | --- | --- | --- | --- |
| IQ2_S | 74 B（`d`, `qs[64]`, `qh[8]`, `scales[8]`） | `iq2s_grid` 1024 エントリ x 8 | 10 bit index を `qs` と `qh` に分割して保持。sign は `qs+32` の別配列。scale は 4 bit x2 に 0.25 係数 | **0.6 - 0.8** |
| IQ3_XXS | 66 B（`d`, `qs[96]`） | `iq3xxs_grid` 256 エントリ x 8（4 bit コード） | sign と 4 bit scale が `aux32` に混在。nibble LUT の値域が IQ2 系と異なる | **1.0 - 1.2** |
| IQ3_S | 110 B（`qs[64]`, `qh[8]`, `signs[32]`, `scales[4]`） | `iq3s_grid` 512 エントリ x 8 | 9 bit index（8 + 1）、sign 配列、64 要素ごとの scale。タイルのフィールド数が最多 | **1.2 - 1.5** |

共通部分（タイル枠、repack、dispatch、kparams、tbo 行、HMX タスクの骨格）は IQ2_XS から流用できる。
型ごとに新規なのは「タイルのフィールド表」「LUT 生成」「HVX カーネルのデコード」の 3 点。
1 型あたり実働 1 日未満 - 1.5 日、4 型揃えて 3 - 4 日という感触。

---

## §8 issue 草案（英語、投稿は未実施）

**Title:** hexagon: add tiled IQ2_XS / IQ2_S / IQ3 support for GSQ-style models

**Body:**

> Hi,
>
> We run Qwen3.8-27B-GSQ-RCO (IQ2_S container, per-type mix: iq2_xxs 24.4%, iq2_xs 15.9%,
> iq1_m 13.2%, iq2_s 13.0%, q2_K 10.7%) on a Snapdragon 8 Elite (HTP v81) with this backend.
> IQ2_XXS and Q2_K already take the tiled path. The IQ2_XS / IQ2_S / IQ3 tensors do not,
> so a large share of the layers falls back to the CPU and the graph is split 262 ways at
> NGL 44. That is the main reason these models cannot be used interactively on the device.
>
> We implemented IQ2_XS locally in the 2.0 style (296 B tile, 512-entry grid LUT, HVX 32x1/32x2
> vec-dot, HMX f16 dequant) to measure the work and the effect. It has no env gate and is on by
> default. test-backend-ops passes 46/46, a full 32x256 identity check matches the reference on
> all 8192 elements, and a 27B run gives the same argmax as the CPU fallback on all 4 steps.
> The graph splits drop from 262 to 246 with just that one type. Wall time did not resolve
> above the ~15% run-to-run noise of our device, so we are not claiming a speedup from one type.
>
> We are prepared to upstream IQ2_XS first, then IQ2_S and the IQ3 variants, if that is useful
> to you. Before we open a PR: is someone already working on IQ2_S-family tiled support
> internally? We would rather join that effort than duplicate it. We also saw requests from
> Inkling 2 Mini users (#33444) for the IQ3 side, which is part of why we are asking.
>
> Happy to share the patch and the measurement scripts.

投稿・PR 作成は所有者の承認後。本フェーズでは草案のみ。

---

## §9 PR 路線の継続判断に必要な残作業

| # | 残作業 | 理由 |
| --- | --- | --- |
| 1 | 比較級の A/B（冷機・cap 一致・3 反復）または 4 型揃えての通し測定 | 1 型では splits 以外がノイズに埋もれる（§5.1） |
| 2 | `MUL_MAT_ID`（MoE）経路の確認 | 今回の測定は dense のみ。GSQ 系でも MoE は別 |
| 3 | PR ブランチから fork 専用物を除去 | `iq2s-device-test/` 配下のスクリプトと probe は上流に出さない |
| 4 | コミットの整理 | 1 型 = 1 コミットにまとめ、生成 table と generator を同じコミットへ |
| 5 | issue 投稿 -> 反応待ち | 「社内で進行中でないか」の回答で工面が変わる |

---

## §10 端末と標準の最終状態

- 標準 4 lib（測定後、`P75E_RESTORED` で確認）:
  base `d950aa96` / cpu `abecaf60` / hexagon `c9dadbde` / skel `cdc628a9`
- モデル: 9,259,510,912 B、sha256 `16c98021...`（不変）
- スパイク lib: `libs/up75`（master）、`libs/up75x2`（IQ2_XS + scale 修正）に隔離
- 端末に残留プロセスなし（`P75E_STRAY` 空、`guard stopped=0 read_error=0`）
- ゲート: 全 run を `gate.sh with --project 27b` で取得。最終 `gate status` は下記

```
== NPU gate status 2026-12-06 01:11:36 ==
lock:   free
token:  (none)
mem:    MemAvailable=8 GB (8824784 kB)
```

（run 中の status は自分自身のロックを `HELD` と表示する。全 run 終了後の上記で解放を確認した。）
