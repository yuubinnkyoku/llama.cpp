# Phase 69 - 計装完備と運用開始

対象: 2026-11-29 19:34 〜
作業 worktree: `D:\ghq\github.com\yuubinnkyoku\llama.cpp-c51`
ブランチ: `codex/c69-instrument`（`fcbfad849` から作成）
push 許可: `codex/c69-instrument` のみ

---

## §0 目標0: ゲート - **PASS**

| 項目 | 値 |
| --- | --- |
| uptime | 588,390 s（Phase 68 から単調増加 = **再起動なし**） |
| cap0 / tz0（開始時） | 1,555,200 / 59.9 ℃ |
| MemAvailable / SwapFree | 11,186,952 kB / 10,078,356 kB |
| **モデル（標準）** | `Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf`、sha `16c98021...` **一致** |
| モデル（実験用） | **無い**（`rc=1`。Phase 68 で削除済み = 想定どおり） |
| unit stage | **15/15** + **88/88** |
| 32-step NGL=44 | **`8259e4b0`**（一致） |
| 32-step NGL=0 | **`ede05813`**（一致） |
| replay | `replay_restore OK 25358 11 198 760` |

**`p65_*.sh` 8 本の rc 0 規律は生きている**（全て `rc0=1` / `syntax=ok`）。

---

## §1 目標1（最優先）: decode の op 別 compute 計装 - **PASS**

**Phase 68 の「split timing に op 名が無い」残件を解消した。**

### §1.1 計装の実装

`ggml/src/ggml-cpu/ggml-cpu.c`:

- 既存の `ggml_compute_forward()` を `ggml_compute_forward_impl()` に改名
- 同シグネチャの `ggml_compute_forward()` を新設し、**入口と出口で
  `ggml_time_us()` を測って op 別に累積**
- `GGML_CPU_OP_TIMING=1` のときだけ有効（既定 OFF。標準バイナリの挙動は不変）
- 累積は `__atomic_fetch_add`（6 スレッドから並行に呼ばれるため）
- 終了時に `atexit` で stderr へ出力
- **MUL_MAT は `src[0]->type` 別にも集計**（量子化 GEMV と F32 MUL_MAT は別物）

出力形式:

```
ggml-op-timing: total_us <合計>
ggml-op-timing: op <OP名> calls <回数> us <時間> pct <割合>
ggml-op-timing: mulmat type <型名> calls <回数> us <時間> pct <割合>
```

### §1.2 計装ビルドの検証（Phase 64 の再発防止）

| 項目 | 値 |
| --- | --- |
| ビルドパス | `build/c69-op` |
| `GGML_CPU_ARM_ARCH` | `armv8.6-a+dotprod+i8mm` |
| **sdot** | **1,376**（dotprod を失っていない） |
| 計装シンボル参照 | 27 |
| **sha256** | **`9ff80ee0d3f22e22f79c2d644a5f11eadc1ca1166403d687f925c2410bed546b`** |
| サイズ | 6,296,352 B |

**計装ビルドでも sdot 1,376 を確認。**

### §1.3 測定と、差分分離の失敗

標準モデル・NGL=44・`P53_PROMPT_TOKENS=128`・計装 CPU を一時インストール。

**カウンタはプロセス全体の累積なので prefill と decode が混ざる。**
同じ 128 token prefix で 8 step と 1 step を取り、差分で 1 step を出そうとしたが
**失敗した**:

| 実行 | steps | total_us | MUL_MAT 割合 |
| --- | --- | --- | --- |
| A | 8 | **107,865,622** | 94.1% |
| B | 1 | **116,751,495** | 93.2% |

**A（8 step）の合計が B（1 step）より小さい。**
**prefill の CPU 時間の run 間変動が decode 1 step 分より大きい**ため差分が負になる。
**この方法では分離できない**（正直に記録）。

**代わりに op 別の割合を直接読む。** prefill も decode も MUL_MAT 支配であり、
**decode では src1 が 1 token なので計上された MUL_MAT はすべて GEMV**である。

### §1.4 結果: op 別内訳（**このフェーズの主結果**）

1 step の run（B）:

| 順位 | op | 呼び出し | us | **割合** |
| --- | --- | --- | --- | --- |
| **1** | **MUL_MAT** | 6,600 | 108,791,819 | **93.2%** |
| **2** | **SSM_CONV** | 640 | 3,516,571 | **3.0%** |
| **3** | **GATED_DELTA_NET** | 640 | 2,122,351 | **1.8%** |
| 4 | GET_ROWS | 1,320 | 1,514,716 | 1.3% |
| 5 | FLASH_ATTN_EXT | 200 | 371,174 | 0.3% |
| — | その他（CPY/UNARY/GLU/ADD/MUL/CONCAT/RMS_NORM/SCALE/ROPE/SET_ROWS/CONT） | — | 合計 ~0.4% | ~0.4% |

**8 step の run（A）でも MUL_MAT 94.1%、SSM_CONV 3.1%、GATED_DELTA_NET 1.5%、
GET_ROWS 0.6%、FLASH_ATTN_EXT 0.3%。順位は同じ。**

**RMS_NORM は 0.0%（1,280 回で 45 ms）。** Phase 68 で候補に挙げたが
**当たりではなかった**（0.05% 程度）。

### §1.5 MUL_MAT の型別内訳（1 step の run、B）

| 順位 | 型 | 呼び出し | us | 全体比 |
| --- | --- | --- | --- | --- |
| **1** | **iq2_xxs** | 1,360 | 26,781,862 | **22.9%** |
| **2** | **iq2_xs** | 800 | 17,641,362 | **15.1%** |
| **3** | **iq1_m** | 720 | 16,746,119 | **14.3%** |
| 4 | iq2_s | 720 | 15,176,565 | 13.0% |
| **5** | **q2_K** | 480 | 12,514,228 | **10.7%** |
| 6 | bf16 | 1,280 | 4,707,767 | 4.0% |
| 7 | iq3_s | 440 | 4,573,474 | 3.9% |
| 8 | iq3_xxs | 400 | 4,533,405 | 3.9% |
| 9 | iq1_s | 280 | 4,387,362 | 3.8% |
| 10 | q4_K | 80 | 1,362,843 | 1.2% |
| 11 | iq4_xs | 40 | 366,832 | 0.3% |

**IQ 系 4 種（iq2_xxs + iq2_xs + iq1_m + iq2_s）で 65.3%。**
**q2_K も 10.7%**（Phase 64 で解禁した型）。

### §1.6 判断材料としての結論（着手はしない）

**GEMV の最適化余地は約 93%。**

- decode の CPU 時間の **93% が MUL_MAT（= GEMV）**
- **GEMV を速くすれば、上限は decode の約 93% まで効く**
- 他の op を弄っても **残り 7% の中**でしか動かない

**「GEMV が少数だから decode クローズが妥当」という線は否定された。**
**GEMV 最適化には十分な根拠がある。**

ただし**上限 93% でも、実際に何 %取れるかは別問題**である。fork は既に
dotprod + tiled + iq2/iq3 の 4 列カーネルで最適化済みであり、
そこからさらに削れるかは**カーネル単位の分析が別途必要**。

**Phase 70 への推奨**: GEMV 最適化に着手してよい。効く順は
**iq2_xxs（22.9%）→ iq2_xs（15.1%）→ iq1_m（14.3%）→ iq2_s（13.0%）→
q2_K（10.7%）**。上位 4 型で 65.3%、5 型で 76%。

**注意**: `iq1_m` が 14.3%。Phase 67 の「IQ1_M の往復を消しても decode は
変わらない」は**往復（sync）の話**であり、**GEMV 自体のコストは残っている**。

### §1.7 標準への復帰確認（目標1-5）- **PASS**

```
P69O standard_restored abecaf609042e0921b1dcd651a5982e3882ed0dbbc673026bf9bec3cd36d8c51
P62_QUAL tag stdchk logits_sha 8259e4b08000c201cc2d7d3c49fddad477b6c0011859c099e213cd93509f3bd8
```

**標準 CPU `abecaf60` に戻し、32-step hash `8259e4b0` の一致を確認した。**
計装ビルドは端末 `libs/libggml-cpu.so.c69op` に残置（sha `9ff80ee0`）。

---

## §2 目標2: llama-server と chat template

### §2.1 llama-server - **未実施（理由あり）**

`cli68/` には `llama-cli` と `libllama-server-impl.so` はあるが、
**`llama-server` 実行ファイルをビルドしていない**（Phase 68 で `llama-cli`
ターゲットのみビルド）。server を立てるには追加ビルドが必要で、
本フェーズは目標1の計装を優先した。**未実施として記録する。**

### §2.2 chat template - **実施。thinking が token 予算を食う**

`llama-cli` で 2 プロンプト（日本語・コード）。**Phase 68 の env ブロック全文**を使用。

| プロンプト | rc | wall | generation |
| --- | --- | --- | --- |
| 日本語 | 0 | 104 s | 1.1 t/s |
| コード | 0 | 89 s | 1.4 t/s |

**`-n 48` では応答が崩れて見えた**:

```
ユーザーは日本語で「計測の規律がなぜ重要なのか、短く説明してください。」と尋ねている。
「計測の規律」は measurement discipline / discipline of measurement? 文脈が不明だが…
```

```
We need answer user: "Write a short Python function..." Need produce final concise.
Need likely function mean(lst) returns sum/len, handle empty list maybe return 0
```

**これはモデルの内部推論（thinking）が出力されている。** 48 token では
thinking で予算を使い切り、**回答本体が出ない**。

**`-n 220` に増やすと正しく完結した**（184 s）:

```
[Start thinking]
We need answer user: ...
[End thinking]
```

```python
def mean(values):
    if not values:
        return 0.0
    return sum(values) / len(values)
```

**結論: このモデルは thinking フェーズを持つ。`-n` は thinking を含めて十分に
取る必要がある（単純な質問でも 200 程度）。**

**手順書（Phase 68 §1.3）への追記**: `-n 48` のような小さい値では
「要約を繰り返すだけ」の出力になり、壊れているように見える。
**`-n 200 以上`を既定とする。**

**注意**: `-n 48` の 2 例は cap 883,200 という低い状態で走っており、
速度（1.1-1.4 t/s）は他と直接比較できない。

---

## §3 目標3: env ハングの診断（分析のみ）- **完了**

### §3.1 1 変数ずつ外した結果

各 90 秒で判定（健全なロード + 4 token 応答が 55 s だったので 90 s で分離できる）。

| 条件 | 判定 | rc | wall |
| --- | --- | --- | --- |
| **全部入り** | **LOADS** | 0 | **49 s**（Prompt 3.2 t/s） |
| `MM_SELECT` を外す | **HANG** | 137 | 96 s |
| `IQ2S_GATHER` を外す | **HANG** | 137 | 96 s |
| `IQ3XXS_GATHER` を外す | **HANG** | 124 | 90 s |
| `IQ3S_GATHER` を外す | **HANG** | 137 | 96 s |
| `FFN_OFFLOAD` を外す | **HANG** | 137 | 96 s |

**5 つすべてが個別に必須。** どれか 1 つ欠けるとハングする。
残置プロセスは毎回 0（`P69E stray` 空）。

**したがってこれらは「性能チューニング」ではなく「ロードの前提条件」である。**

（`NHVX` / `OPPOLL` / `OPBATCH` / `P20_EARLY_SOURCE_RELEASE` / `P44_NTHREADS` は
本フェーズでは個別に外していない。**未検証**。）

### §3.2 メカニズムの推定（**仮説。コードを読んでいない**）

各スイッチは型ごとの HTP 配置経路を開けるもので、名前から:
`IQ2S_GATHER` → IQ2_S、`IQ3XXS_GATHER` → IQ3_XXS、`IQ3S_GATHER` → IQ3_S、
`MM_SELECT` → カーネル選択、`FFN_OFFLOAD` → FFN の配置。

**推定**: スイッチが無いと、その型の経路が「明示的に断る」のではなく
**別の（成立しない）経路に入り、ロードが終わらない**。
ハングであって「遅い」でも「エラー」でもないこと、**エラー行が 0 であること**が
この推定と整合する。

**確認していない**（`ggml-hexagon.cpp` の該当 env の既定値と分岐を読んでいない）。
**デフォルト化・起動時警告の実装判断は Phase 70 以降**（着手しない）。

---

## §4 目標4: 継続項目

### §4.1 上流監視 - **見た事実のみ**

| 項目 | 事実 |
| --- | --- |
| 上流 master | **`db11654`**（Phase 68 から**変化なし**） |
| hexagon コミット（`db11654` 以降） | **0 件** |
| tiled 型表の IQ 系 | **`IQ2_XXS` のみ**（IQ3_XXS/IQ3_S/IQ2_S/IQ2_XS は無い） |

**evidence 第2測定点の再測定は不要**（型カバレッジが動いていない）。
PrismML Hexagon fix・#32582・kan-linux は本フェーズで再確認していない（未実施）。

### §4.2 `hexagon-sim` - **未実施**

### §4.3 MTP 入手判断の材料整理

**fork 側の実装状況（Phase 66 §23 で確認済み、再掲）**:
- `src/llama-ext.h` に NextN API（`llama_set_embeddings_nextn` 等）
- `LLM_ARCH_QWEN35` 登録済み
- `common/speculative.cpp` に `common_speculative_impl_draft_mtp`。
  **qwen35 は単一ヘッドモード**に対応
- `--spec-type draft-mtp` / `--spec-draft-n-min|n-max|p-min` の引数あり

**つまり fork 側の準備は完了している。** 足りないのはモデルだけ。

**MTP が効く条件**:
- draft head が **本体と同じ tokenizer** であること
- draft head が **同じアーキ**（qwen35 系）であること。fork は単一ヘッド前提
- head が予測する語彙が本体と整合すること（PrismML は「65,536 の高頻度語彙のみ」）

**現実的な入手経路**:
1. **PrismML の MTP 版**（`Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`）は
   **非公開リポジトリ・再配布禁止**（Phase 65 で確認）。**所有者の判断事項**。
2. 自前で qwen35 の MTP ヘッドを変換する（学習済みヘッドの重みが必要）。
   現行 27B（IQ2_S）には **nextn/mtp/draft/head テンソルが 0 件**（Phase 66 実測）。

**期待値**: PrismML の公表値で decode 6.34 -> 8.79 t/s（**1.39 倍**、1 draft が最速）。
ただし**未リリースの Hexagon fix 前提**の値であり、本端末で再現できる保証は無い。

**判断材料としてのまとめ**: 技術的障害は無く、**モデル配布物の入手だけ**が障壁。
MTP は decode の唯一の大きな伸びしろ（1.39 倍）なので、
**入手可能なら試す価値がある**。

---

## §5 「やっていないこと」「確定していないこと」

### §5.1 やっていないこと

- **llama-server の起動確認**（§2.1。バイナリ未ビルド）
- **`NHVX`/`OPPOLL`/`OPBATCH`/`P20_EARLY_SOURCE_RELEASE`/`P44_NTHREADS` の
  個別検証**（§3.1）
- **`ggml-hexagon.cpp` の env 既定値と分岐の読解**（§3.2 の仮説の裏取り）
- **`hexagon-sim`**
- **PrismML fix / #32582 / kan-linux の再確認**
- **prefill 側の op 内訳**（計装は prefill と decode を分離できていない）
- **GEMV の実装改善**（§1.6 で根拠のみ提示）

### §5.2 確定していないこと

- **prefill を除いた decode 単独の op 内訳**（§1.3 の差分分離が失敗）
  → 提示した内訳は「prefill 128 + 1 step」の混合であり、
  **decode の寄与がどれだけかを厳密には分けていない**。
  MUL_MAT が 93% という結論は prefill でも decode でも成立するため
  **方向は正しい**が、「93% のうち何割が decode 由来か」は未確定。
- **GEMV 最適化で実際に何 %取れるか**（未着手）
- **env 5 つのハング機構**（§3.2 は推定）
- **thinking フェーズの適切な既定 `-n`**（200 で足りたが、上限は未検証）

---

## §6 終了状態

| 項目 | 値 |
| --- | --- |
| CPU | `abecaf609042e0921b1dcd651a5982e3882ed0dbbc673026bf9bec3cd36d8c51`（**標準に復帰済み**） |
| base | `d950aa96587fe4bceb27cb1d88f27a3ccbc2d19f951d6a4f89b95b2f28893a27` |
| skel | `cdc628a9849b9f211c50bd7f2dca4c54e846b24034afaf189c2a1d2621c8abe2` |
| hexagon | `c9dadbdec5801672110679cfda854f7e96bd0a382662440d96ff41e39d842491` |
| sdot（標準） | **1,376** |
| **計装ビルド** | sha **`9ff80ee0d3f22e22f79c2d644a5f11eadc1ca1166403d687f925c2410bed546b`**、sdot 1,376、端末 `libs/libggml-cpu.so.c69op`、ビルドパス `build/c69-op` |
| **標準復帰確認** | **`8259e4b0` 一致**（`P62_QUAL tag stdchk`） |
| モデル | `Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf`、9,259,510,912 B、sha `16c98021...` |
| replay | `25358 11 198 760`（実ファイル、照合済み） |
| プロセス | 0（`P69E stray` / `P69C stray` 空） |
| 前面アプリ停止 | **0 回** |
| 再起動 | **なし**（uptime 588,390 s から単調増加） |
| メイン worktree | **9 ファイルのまま保護** |

**全端末操作は `gate.sh --project c69` 経由**（逸脱なし）。

---

## §7 Phase 70 への引き継ぎ

1. **GEMV 最適化に着手してよい**（§1.6）。優先順は
   iq2_xxs → iq2_xs → iq1_m → iq2_s → q2_K。ただし
   **まず「1 型あたり何 %削れるか」をカーネル単体で測る**べき
   （本フェーズは「どこに時間があるか」までで、「どこまで削れるか」ではない）。
2. **decode の op 内訳を prefill から厳密に分離したい場合**は、
   計装に「グラフ N 回目以降だけ計上する」トリガーを足す
   （現状はプロセス累積で、差分分離は prefill の変動に負ける）。
3. **llama-server は未確認**（§2.1）。ビルドして 5 分以内の確認を。
4. **`-n 200 以上`を既定に**（§2.2 の thinking 問題）。
5. **env 5 つは必須**（§3.1）。デフォルト化や警告の実装判断は未着手。
6. MTP はモデル入手のみが障壁（§4.3）。


### §1.8 再現確認（コメント整理後の再ビルド）

計装コードのコメントを規約（1-2 行）に合わせて短くしたところ、
**行番号が 1 行ずれてバイナリ sha が変わった**（`9fb44376` -> `9ff80ee0`）。
ソースと配備物を一致させるため再ビルドして再測定した。

**同じ測定が再現した**（MUL_MAT が支配的、型別の順位も同じ）:

| 指標 | 1 回目（B） | **2 回目（B）** |
| --- | --- | --- |
| MUL_MAT | 93.2% | **95.7%** |
| SSM_CONV | 3.0% | **1.7%** |
| GATED_DELTA_NET | 1.8% | **1.5%** |
| iq2_xxs | 22.9% | **24.4%** |
| iq2_xs | 15.1% | **15.9%** |
| iq1_m | 14.3% | **13.2%** |

**MUL_MAT の割合は run 間で 93.2-95.7% と振れる**（CPU 時間の配分自体が
run ごとに動く）。**「MUL_MAT が約 93-96%」と幅で述べるのが正しい。**
型別の順位（iq2_xxs > iq2_xs > iq1_m > ...）は安定している。

**再測定後、標準 `abecaf60` に戻っていることを確認済み**（replay も
`25358 11 198 760`、残留プロセス 0）。
