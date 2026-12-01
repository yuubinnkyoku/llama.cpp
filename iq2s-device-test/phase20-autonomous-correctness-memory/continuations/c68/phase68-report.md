# Phase 68 - 実用化・知見集約フェーズ

対象: 2026-11-29 17:35 〜
作業 worktree: `D:\ghq\github.com\yuubinnkyoku\llama.cpp-c51`
ブランチ: `codex/c68-consolidate`（`3874bd424` から作成）
push 許可: `codex/c68-consolidate` のみ

---

## §0 目標0: ゲート - **PASS**

`gate.sh with --project c68` 経由で実行。

| 項目 | 値 |
| --- | --- |
| uptime | 579,827 s（Phase 67 から単調増加 = **再起動なし**） |
| cap0 / tz0（開始時） | 1,785,600 / 58.8 ℃ |
| MemAvailable / SwapFree | 9,712,092 kB / 9,785,008 kB |
| **モデル（標準）** | `Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf`、9,259,510,912 B、sha `16c98021...` **一致** |
| **モデル（実験用）** | `...-iq1mfix.gguf`、9,320,787,072 B、sha `36adf01d...` **一致** |
| unit stage | **15/15** + **88/88** |
| 32-step NGL=44 | **`8259e4b0`**（一致） |
| 32-step NGL=0 | **`ede05813`**（一致） |
| replay | `replay_restore OK 25358 11 198 760` |

**モデル存在確認をゲートに組み込んだ運用が機能している**（両モデルとも
`P67_MODEL_OK`。存在しなければ「意図的削除を先に疑え」というヒントを出す）。

### §0.1 目標0-3: `p65_*.sh` への rc 0 規律の適用 - **完了**

**監査結果**: 8 本すべてが `SPLIT_RUN rc [0-9]+`（任意の rc を受理）を使っており、
`p66_rundir` を使っていなかった。**Phase 67 で判明した
「拒否された run も `SPLIT_RUN rc 2 dir <直前のrun>` を出す」罠に対して無防備**だった。

**対策**: 8 本すべてで `SPLIT_RUN rc [0-9]+ dir` を `SPLIT_RUN rc 0 dir` に変更。

| スクリプト | 変更後 |
| --- | --- |
| `p65_abba.sh` / `p65_abba2.sh` | rc0=1 / generic=0 / syntax ok |
| `p65_decngl.sh` / `p65_decngl2.sh` | rc0=1 / generic=0 / syntax ok |
| `p65_mdev.sh` / `p65_ngl.sh` | rc0=1 / generic=0 / syntax ok |
| `p65_split.sh` / `p65_thr.sh` | rc0=1 / generic=0 / syntax ok |

旧版は各 `*.sh.bak-c68` に残置。**rc 0 以外は受理されないため、
拒否された run は「run ディレクトリ無し」として検出される。**

---

## §1 目標1: 実用プリセットの確定

### §1.1 複合シナリオ測定（3フェーズ繰り越しを解消）

**標準モデル・NGL=44・512 token prefill + 128 token decode**、3 run。

| run | prefill 512 ms | decode 128 step ms | 合計 wall | cap0 |
| --- | --- | --- | --- | --- |
| c2-1 | **142,737.62** | **1,025.48** | **313 s** | 1,785,600 -> 1,555,200 |
| c2-2 | 105,681.53 | 1,082.59 | 287 s | 1,555,200 -> 1,113,600 |
| c2-3 | 112,553.26 | 1,053.57 | 293 s | 1,113,600 |

**実用体感の基準値: 512 token の入力 + 128 token の生成で約 287-313 秒（約 5 分）。**

内訳の読み方:
- prefill 512 = 105.7-142.7 s（**3.6-4.8 token/s**）
- decode = 1,025-1,083 ms/step（**0.92-0.98 token/s**）

**注意**: この 3 run は cap が 1,785,600 -> 1,113,600 まで降下している。
**run 間の比較には使えない**（各 run 内の内訳は有効）。decode が
Phase 66/67 の 805-812 ms より遅いのは cap が低いため。

**測定の障害**: `p53_run.sh` の steps 上限が既定 64 だったため、128 decode が
最初は拒否された（`exit 2`、16 s）。`P53_STEPS_MAX=128` で解消。

### §1.2 llama-cli での実用確認 - **当初ハング、原因を特定して解決**

#### 現象

既存の `cli63` で `-ngl 44` を指定すると
**"Loading model..." で 480-905 秒ハング**（rc 137）。

切り分け:

| 条件 | 結果 |
| --- | --- |
| `-ngl 0`（CPU のみ） | **rc 0、43 秒で完走**（Prompt 2.1 / Generation 1.0 t/s） |
| `-ngl 44`（HTP）、素の env | **186 秒でハング**（rc 137、エラー行 0） |
| `-ngl 44`、**probe と同じ env ブロック** | **rc 0、55 秒で完走** |

#### 原因

**env ブロックの欠落**。probe（`run53.sh`）は次のスイッチを渡しているが、
素の llama-cli 呼び出しでは渡していなかった:

```
GGML_HEXAGON_MM_SELECT=1 GGML_HEXAGON_IQ2S_GATHER=1 GGML_HEXAGON_IQ3XXS_GATHER=1
GGML_HEXAGON_IQ3S_GATHER=1 GGML_HEXAGON_OPBATCH=1280
P20_EARLY_SOURCE_RELEASE=1 P44_NTHREADS=8
```

**これらは「性能チューニング」ではなく、このモデル（IQ2_S/IQ3 混在）を
HTP で読むための必須条件だった。** 無いとロードでハングする。

（当初 `cli63` のライブラリ不一致を疑い、現行ソースから `build/c68-cli` を
再ビルドして `cli68/` を作った（skel `cdc628a9` で一致）。
**しかし不一致は原因ではなく、ハングは再現した。** env が真因。）

#### 成功時の記録

| 項目 | 値 |
| --- | --- |
| rc / wall | **0 / 55 s** |
| **prompt** | **3.2 t/s** |
| **generation** | **1.5 t/s** |
| **tiled 発動** | **calls 1,572 / rows_ok 1,572 / supported_ok 14,934** |
| エラー行 | 0 |

**env 操作なしでも tiled は発動している**（`GGML_CPU_TILED_MM_COUNT=1` で確認）。
Phase 64 の「tiled は既定 ON で実経路に効いている」が llama-cli でも裏付けられた。

### §1.3 **実用プリセット手順書**（この節だけで再現できること）

#### 必要なもの

| 種別 | ファイル | sha256 |
| --- | --- | --- |
| CPU | `libggml-cpu.so` | `abecaf609042e0921b1dcd651a5982e3882ed0dbbc673026bf9bec3cd36d8c51` |
| base | `libggml-base.so` | `d950aa96587fe4bceb27cb1d88f27a3ccbc2d19f951d6a4f89b95b2f28893a27` |
| hexagon | `libggml-hexagon.so` | `c9dadbdec5801672110679cfda854f7e96bd0a382662440d96ff41e39d842491` |
| skel | `libggml-htp-v81.so` | `cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2` |
| モデル | `Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf` | `16c9802111aa9ef3acde465188d6d601f8db128ee3d828ad983a5caca4135ecb` |

配置: `/data/local/tmp/c46-27b/libs/`（4 点）。**シンボリックリンクではなく実ファイル**であること。
モデル: `/data/local/tmp/llama.cpp/models/`（9,259,510,912 B）。

#### 接続

```
adb connect 192.168.55.15:5555
```

`gate.sh with --project <name> -- <command>` で包む（端末は共有资源のため必須）。

#### env（**必須。欠けるとロードでハングする**）

> **Phase 72 訂正**: `GGML_HEXAGON_FFN_OFFLOAD` は**このリストから削除した**。
> 既定値が 1 で、ここで渡していたのも 1 だったため**設定しても何も変わらない**
> （Phase 70 のコード読解と実測で確認）。必須なのは
> `MM_SELECT` / `IQ2S_GATHER` / `IQ3XXS_GATHER` / `IQ3S_GATHER` の 4 つ。

```
LD_LIBRARY_PATH=<libs> ADSP_LIBRARY_PATH=<libs>
GGML_HEXAGON_DEVICES=HTP0:0
GGML_HEXAGON_MM_SELECT=1
GGML_HEXAGON_IQ2S_GATHER=1
GGML_HEXAGON_IQ3XXS_GATHER=1
GGML_HEXAGON_IQ3S_GATHER=1
GGML_HEXAGON_NHVX=8
GGML_HEXAGON_OPPOLL=0
GGML_HEXAGON_OPBATCH=1280
P20_EARLY_SOURCE_RELEASE=1
P44_NTHREADS=8
```

任意: `GGML_CPU_TILED_MM_COUNT=1`（tiled 発動回数の確認用）、
`GGML_SCHED_SPLIT_TIMING=1`（split 内訳。**stderr に出る**）。

#### llama-cli の引数

```
llama-cli -m <model> -ngl 44 -c 512 -n 16 -t 6 --temp 0 --no-warmup -st -p "<prompt>"
```

- `-ngl 44`: 64 層中 44 層を HTP に（**Phase 66/67 で prefill・decode とも最良と確定**）
- `-t 6`: スレッド 6（Phase 65 で 6 と 8 は同等、4 は 24.6% 遅いと確定）
- `-c`: 512 は prefill 512 + decode 128 が収まる最小級。必要なら 1024 まで

#### 終了条件

- **llama-server を立てる場合は 5 分以内に必ず終了**（常駐禁止）
- プロセス残留 0 を確認: `ps -A -o PID,NAME | grep -c llama`
- **前面アプリを止めない**（`p53_run.sh` はフェイルセーフ版）

#### 速度の現況（**誇張なしの実測値**）

| 指標 | 値 | 条件 |
| --- | --- | --- |
| prefill 128 | 約 27-30 s | Phase 64/65、cap 1,555,200-1,670,400 |
| prefill 512 | 105.7-142.7 s | 本フェーズ、cap 1,113,600-1,785,600 |
| **decode** | **805-812 ms/step（約 1.24 t/s）** | Phase 66/67、cap 1,996,800 |
| decode（低 cap 時） | 1,025-1,083 ms/step（約 0.95 t/s） | 本フェーズ、cap 1,113,600-1,555,200 |
| **複合（512 + 128）** | **287-313 s（約 5 分）** | 本フェーズ |
| llama-cli 体感 | prompt 3.2 / generation 1.5 t/s | 本フェーズ、短い prompt |

**無線経由（adb over TCP）の転送は計測に含まれない。** 数値は端末内の実行時間。

---

## §2 目標2: decode 次点の分析（着手しない）

### §2.1 1-token GEMV 経路の支配 op（split 内訳）

複合シナリオの run（c2-1、512 prefill + 128 decode）の `stderr.txt` から
`ggml-sched-split` を取得。**1 グラフ分の構造**は次の 6 split（864 本の総数は
prefill/decode の各ステップ分）:

| split | backend | nodes | compute_us | **sync_us** |
| --- | --- | --- | --- | --- |
| **0** | **CPU** | **1270** | **8,157,990** | 0 |
| 1 | HTP0:0 | 649 | 113,675 | 12,013 |
| **2** | **CPU** | **1** | 165,980 | **1,313,987** |
| 3 | HTP0:0 | 133 | 465 | 2 |
| **4** | **CPU** | **1** | 128,289 | **180,402** |
| 5 | HTP0:0 | 1794 | 111,811 | 2 |

**CPU split 0 が 1,270 ノードで compute 8.16-10.92 s。これが支配的。**
HTP 側は 3 split 合計でも compute 0.23 s 程度。

**層単位の op 内訳は取得できていない。** `ggml-sched-split` は split 単位の
集計であり、op 名を持たない。op 単位にするには `GGML_SCHED_DEBUG=2` の
ノード列挙（Phase 66/67 で使用）とノード毎の時間が必要だが、
**ノード毎の compute 時間を出す仕組みが無い**ため、現状は「CPU split に
1,270 ノード・8-11 s」までしか言えない。

**ウォームアップ込みの比率は使っていない**（Phase 65 の教訓）。上表は
1 グラフ分の生値で、比率の議論には使わない。

### §2.2 sync の正体

**split 2 と split 4（いずれも CPU・1 ノード）に巨大な sync がある**:
- split 2: **sync 1,313,987 us（1.31 s）**、compute 165,980 us（0.17 s）→ **sync は compute の 7.9 倍**
- split 4: **sync 180,402 us（0.18 s）**、compute 128,289 us（0.13 s）→ 1.4 倍

この 2 つは Phase 66 §2.3 で特定した **IQ1_M の 2 テンソル**
（`blk.31.ffn_gate.weight` / `blk.33.ffn_gate.weight`）が CPU に落ちてできる
往復である。**sync の向きは「CPU が HTP の完了を待つ」**（CPU 側の split に
sync が計上されている）。

**decode 1 step あたりへの換算**: **できない。** Phase 67 で実際にこの 2 往復を
消した派生モデルを作り、decode が変わらなかった（中央値 804.9 -> 772.3、
t=-1.18）。**1.31 s は 1 グラフの集計値であって、1 ステップのコストではない。**
Phase 66 §2.6 の注記（「絶対値を 1 step の削減見込みに使うな」）が実証された。

### §2.3 次の一手の候補と**私見**

| 候補 | 内容 | 評価 |
| --- | --- | --- |
| **① CPU GEMV の最適化** | iq2/iq3 の repack/GEMV、ARM 特性フラグ | **効果は未測定。** dotprod+tiled で CPU は既に 2.3 倍改善済み（Phase 64）。残る余地はあるが、Phase 66/67 で 2 つの仮説（NGL=0 有利・IQ1_M 往復）が連続で外れており、**当て推量で着手すべきでない** |
| **② MTP / speculative** | draft head で forward 回数を削減 | **モデル待ち**（27B に draft head が 0 件＝Phase 66 §23）。fork 側の実装は既にある。**入手は所有者の判断事項** |
| **③ 現状維持** | 805 ms/step（1.24 t/s）を実用水準とする | **最も妥当** |

**私見: ③ 現状維持を基本とし、① に進むなら「まず測る」ことを条件とすべき。**

理由:
1. **decode は 4 フェーズ追いかけて、直近 2 つの仮説がどちらも外れた。**
   次の一手は当て推量ではなく、**先に「CPU split 0 の 1,270 ノードのうち
   何が時間を使っているか」を計測する手段を用意すべき**（ノード毎の時間計装）。
   それが無いまま GEMV を弄ると、また外れる可能性が高い。
2. **1.24 t/s は用途を選べば実用**。長文生成より、短い応答・バッチ処理・
   エージェントの内部処理には足りる。**複合 5 分という基準値**（§1.1）が
   あるので、ユーザーは待ち時間を予測できる。
3. **MTP が唯一の大きな伸びしろ**（公表値で 6.34 -> 8.79 t/s、1.39 倍）。
   ただしモデル配布物の入手が前提で、技術的作業ではない。

**Phase 69 への推奨**: ①に進むなら「ノード毎の compute 時間を計装する」を
最初の作業にする（`GGML_SCHED_DEBUG=2` の列挙に時間を足す small patch）。
それで支配 op を特定してから最適化に入る。

---

## §3 目標3: 実験用モデルの片付け - **完了**

### §3.1 削除前の確認

再生成可能性を確認:
- 変換スクリプト: `continuations/c67/p67_requant.py`（Phase 67 でコミット済み）
- 派生 sha: `36adf01d833aa4b3d1b6c9aa7153f382b7904ca35a1432a0c8a18cbf1fdcaa1c`
- `WANT_MODEL_BYTES=9320787072` の指定方法: Phase 67 報告書 §5.1

**標準モデルから再生成できる。** 削除前にも sha を再記録した（`36adf01d...` 一致）。

### §3.2 削除の実行（NPU ゲート経由）

```
=== before
-rw-rw-rw- 1 shell shell 9320787072 ... Qwen3.8-27B-GSQ-RCO-IQ2_S-iq1mfix.gguf
-rw-rw-rw- 1 shell shell 9259510912 ... Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
/dev/block/dm-64 454G 433G   20G  96% /data/user/0

=== after
-rw-rw-rw- 1 shell shell 9259510912 ... Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
/dev/block/dm-64 454G 425G   29G  94% /data/user/0
```

| 項目 | 値 |
| --- | --- |
| 削除したファイル | `Qwen3.8-27B-GSQ-RCO-IQ2_S-iq1mfix.gguf`（9,320,787,072 B） |
| 削除前 sha | `36adf01d833aa4b3d1b6c9aa7153f382b7904ca35a1432a0c8a18cbf1fdcaa1c` |
| **空き容量** | **20 GB -> 29 GB** |
| **標準モデル（削除後 sha 照合）** | `16c9802111aa9ef3acde465188d6d601f8db128ee3d828ad983a5caca4135ecb` **一致** |

**標準モデルは無事。** 端末上のモデルは 1 本だけになった。

### §3.3 目標5の prefill ABBA は実施しなかった

派生モデル（48->16 split）の prefill ABBA は、**削除前に測る必要があった**が
実施していない。理由: decode で差が出なかった（Phase 67）ため優先度を下げ、
**先に削除して容量を戻す方を選んだ**。未実施として記録する。

---

## §4 目標4: 上流監視 - **見た事実のみ**

| 項目 | 事実 |
| --- | --- |
| 上流 master | **`db11654`**（Phase 67 の `6d8a888` から更新） |
| **hexagon コミット（`6d8a888` 以降）** | **0 件** |
| tiled 型表の IQ 系 | **`IQ2_XXS` のみ**（IQ3_XXS/IQ3_S/IQ2_S/IQ2_XS は無い） |
| 上流の IQ1_M | **無い** |
| **PrismML Hexagon fix** | **未リリース**（`released_build` が空、`testing_build.status: not released`） |

**したがって evidence 第2測定点の再測定は不要**（型カバレッジが動いていない）。
**「今回の主結果になる」とされた条件は成立していない。**

#32582 と kan-linux/ggml-hexagon は本フェーズで確認していない（未実施）。

---

## §5 「やっていないこと」「確定していないこと」

### §5.1 やっていないこと

- **派生モデルの prefill ABBA**（§3.3。削除済みなのでもう測れない。再生成は可能）
- **ノード毎の compute 時間の計装**（§2.3 の推奨。Phase 69 の最初の作業）
- **#32582 / kan-linux の監視**
- **hexagon-sim**
- **llama-server での確認**（llama-cli のみ。server は未起動）
- **chat template / EOG の明示確認**（既定のまま動作。テンプレートの妥当性は未評価）
- **`p65_*.sh` の廃止判断**（rc 0 修正のみ適用。一本化は未実施）
- **実験用モデルの再生成テスト**（スクリプトは残っているが、削除後に再実行していない）

### §5.2 確定していないこと

- **CPU split 0（1,270 ノード）の中で何が時間を使っているか**（§2.1。
  op 単位の内訳は取得できていない）
- **GEMV 最適化の効果量**（未着手・未測定）
- **prefill への派生モデルの影響**（§3.3。測らずに削除した）
- **llama-cli の 3.2 / 1.5 t/s が probe の数値と整合するか**
  （prompt 長・生成長が違うため直接比較していない）
- **chat template が期待通りに適用されているか**（出力内容の妥当性は未評価）

---

## §6 終了状態

| 項目 | 値 |
| --- | --- |
| CPU | `abecaf609042e0921b1dcd651a5982e3882ed0dbbc673026bf9bec3cd36d8c51`（載せ替えなし） |
| base | `d950aa96587fe4bceb27cb1d88f27a3ccbc2d19f951d6a4f89b95b2f28893a27` |
| skel | `cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2` |
| hexagon | `c9dadbdec5801672110679cfda854f7e96bd0a382662440d96ff41e39d842491` |
| sdot | **1,376** |
| ビルドパス | `build/c63-test`（標準）、`build/c68-cli`（llama-cli 一式） |
| **モデル（残置）** | `Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf`、9,259,510,912 B、sha `16c9802111aa9ef3acde465188d6d601f8db128ee3d828ad983a5caca4135ecb` |
| replay | `25358 11 198 760`（実ファイル、`replay_restore OK` で照合） |
| プロセス | 0（`P68L stray` 空） |
| 前面アプリ停止 | **0 回** |
| 再起動 | **なし**（uptime 579,827 s から単調増加） |
| メイン worktree | **9 ファイルのまま保護** |
| **空き容量** | **29 GB** |

### §6.1 NPU ゲート status

本フェーズの端末操作はすべて `gate.sh with --project c68` 経由で実行した
（**Phase 67 の逸脱を繰り返していない**）。状態確認・push・削除を含む。

開始時の status:

```
== NPU gate status 2026-11-29 17:36:04 ==
lock:   HELD project=inkling2 pid=1426 since=2026-11-29 17:35:02 heartbeat_age=1s
queue:  0 jobs
mem:    MemAvailable=6 GB (6985280 kB)
```

**ロックは `inkling2` が保持していたため、待機ポリシーどおりブロックして待ち、
取得後に実行した。** 他プロジェクトの実行中に割り込んだ測定は無い。

---

## §7 Phase 69 への引き継ぎ

1. **decode 次点**: ①に進むなら**ノード毎の compute 時間の計装が先**（§2.3）。
   当て推量での GEMV 弄りは 2 連敗の再演になる。
2. **実用運用の開始**: §1.3 の手順書で再現できる。**env ブロックが必須**という
   罠を必ず共有すること（無いとロードでハングする）。
3. **evidence 第2測定点**: 上流の型対応待ち（§4）。`cli65` で即測れる状態。
4. **MTP**: draft head 付きモデルの入手判断（所有者）。
5. **prefill の残る余地**: decode は打ち止め気味だが、prefill 512 が
   105-143 s（3.6-4.8 t/s）で、こちらは未探索。

### §6.2 終了時の実測（最終確認、ゲート経由）

```
abecaf60...  libggml-cpu.so
d950aa96...  libggml-base.so
c9dadbde...  libggml-hexagon.so
cdc628a9...  libggml-htp-v81.so
so_links=0
replay=25358 11 198 760
replay_is_link=0
procs=0
uptime 586,421 s
free 29 GB
models: Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf 9,259,510,912 B のみ
```

**4 本のライブラリは Phase 66 の標準のまま。`.so` は実ファイル（リンク 0）。
`replay.txt` も実ファイルで値も正しい。プロセス 0。再起動なし。
モデルは標準 1 本のみ（実験用は削除済み）。空き 29 GB。**

### §6.3 ゲート status（測定報告の要件）

開始時は `inkling2` がロックを保持していたため**待機ポリシーどおりブロックして待ち**、
取得後に実行した。最終確認後は `lock: free`。

```
== NPU gate status 2026-11-29 19:26:38 ==
lock:   free
queue:  0 jobs
token:  (none)
mem:    MemAvailable=8 GB (8845520 kB)
```

**本フェーズの端末操作はすべてゲート経由。Phase 67 の逸脱は繰り返していない。**
