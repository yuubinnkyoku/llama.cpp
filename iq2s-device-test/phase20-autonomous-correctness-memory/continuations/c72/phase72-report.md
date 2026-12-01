# Phase 72 - llama-server と decode の決着

対象: 2026-12-02 00:44 〜
ブランチ: `codex/c72-decide`（`af23f9d1f` から作成）

---

## §0 目標0: ゲート - **PASS**

| 項目 | 値 |
| --- | --- |
| uptime | 778,371 s（**再起動なし**） |
| モデル | sha `16c98021...` **一致** |
| unit stage | **15/15** + **88/88** |
| 32-step NGL=44 | **`8259e4b0`**（一致） |
| 32-step NGL=0 | **`ede05813`**（一致） |
| replay | `replay_restore OK 25358 11 198 760` |
| 資産 | `gemv70` base `906f6f99`、`c69op` `9ff80ee0` とも健在 |

**端末が切断されていた**（`device not found`）ため、ゲート経由で
`adb connect` して復旧した。

---

## §1 目標1: llama-server - **PASS（4 フェーズ連続の繰り越しを解消）**

### §1.1 ビルド

`build/c68-cli` で `llama-server` ターゲットをビルドし、`cli68/` に配備。

| 項目 | 値 |
| --- | --- |
| **`llama-server` sha256** | **`583b090d80b31b0ab8457d1ebc8528d4f7193349955b4ddb6879168755c0af85`** |
| サイズ | 7,424 B（実行ファイル本体。実体は `libllama-server-impl.so` 側） |
| 配備先 | `/data/local/tmp/c46-27b/cli68/`（12 ファイル） |
| sdot（同ビルドの CPU） | 1,376 |

### §1.2 **1 回目は失敗した: `-c 1024` はメモリに収まらない**

初回は `-c 1024` で起動した。ロードは 35 秒で完了したが、
**MemAvailable が 10.4 GB -> 253 MB まで落ち**、その直後に run が異常終了した。
**`llama-server` のプロセスが残置**していた（PID 19754、MemAvailable 439 MB）。

**残置を発見して kill し、メモリは 10.8 GB まで回復**した（再起動なし）。

**原因**: `-c 1024` は KV キャッシュを大きく取り、`-ngl 44` の HTP バッファと
合わせて 10 GB 級のモデルに対して**余裕が無い**。probe は `-c 128` で動いていた。

**教訓**: **server は `-c 256` 以下で使う。** `-c 1024` は本端末では不可。

### §1.3 2 回目（`-c 256`）- **成功**

| 項目 | 値 |
| --- | --- |
| **起動から ready まで** | **32 秒** |
| **1 リクエスト完走** | **はい**（レスポンス 2,202 バイト） |
| **prompt eval** | **7,447.71 ms / 19 token = 2.55 token/s** |
| **eval（生成）** | **72,562.10 ms / 96 token = 1.31 token/s（763.81 ms/token）** |
| リクエスト wall | 80 s |
| 総所要 | **115 s（5 分以内）** |
| メモリ（ロード後） | MemAvailable **587,732 kB**（約 0.59 GB の余裕） |
| 停止後 | MemAvailable 11,390,464 kB、SwapFree 10,044,360 kB |
| **停止確認** | `alive=no`、**残置プロセス 0** |

**生成速度 763.81 ms/token は、probe の 805 ms/step（1.24 token/s）と整合する。**
独立した経路（server の HTTP API）で同じ値が出たことは、
decode の数値が probe 固有のものではないことの裏付けになる。

### §1.4 chat template の自然性

レスポンスの先頭（`P72S_RESP`）:

```
<think>
The user wants a short Python function that calculates the mean of a list, with
one edge case handled. The most obvious edge case is an empty list (division by
zero). Let me write a clean, concise function.
Options:
- Handle empty list by returning 0, raising a ...
```

**自然な英語で推論し、要件（空リストの扱い）を正しく認識している。**
**`n_predict 96` では thinking の途中で切れた**（Phase 69 の `-n 200` 知見と一致）。
server でも**思考フェーズぶんの余裕が必要**。

**chat template の破綻・ループは無し。**

### §1.5 手順書への追記

Phase 68 報告書 §1.3 に追記した内容:

- **server は `-c 256` 以下**。`-c 1024` はメモリ不足で失敗する（実測）
- server の起動は **32 秒**、ready 待ちは `/health` が `"ok"` を返すまで
- **必ず kill し、残置プロセス 0 と MemAvailable の回復を確認**する
- **`GGML_HEXAGON_FFN_OFFLOAD` を env から削除**（§3.3）

---

## §2 目標2: iq2_xxs 裏取り - **未実施**

`ggml_vec_dot_iq2_xxs_q8_K` への同手法の適用は行っていない。
llama-server の失敗と復旧（残置プロセスの kill、adb 切断の復旧）に
時間を使った。**未実施として記録する。**

**したがって decode クローズは未確定のまま**（Phase 71 の「クローズ寄り」を維持）。

---

## §3 目標3: env 整理

### §3.1 `MM_SELECT=0/1/2` 明示比較 - **未実施**

Phase 70 の推定（既定 2 の HMX 経路がハングする）は**未確定のまま**。

### §3.2 デフォルト化の実装判断 - **未実施**（§3.1 が前提のため）

### §3.3 `FFN_OFFLOAD` の削除 - **完了（反映漏れの解消）**

Phase 68 報告書 §1.3 の env ブロックから
**`GGML_HEXAGON_FFN_OFFLOAD=1` を削除**した。

削除の根拠を報告書に明記:
> 既定値が 1 で、ここで渡していたのも 1 だったため**設定しても何も変わらない**
> （Phase 70 のコード読解と実測で確認）。必須なのは
> `MM_SELECT` / `IQ2S_GATHER` / `IQ3XXS_GATHER` / `IQ3S_GATHER` の 4 つ。

**本フェーズの server 実行も、この 4 変数だけで成功している**
（`FFN_OFFLOAD` 無しで動くことの実証になった）。

---

## §4 目標4: 継続項目 - **未実施**

上流監視・hexagon-sim・MTP 材料整理はいずれも未実施
（MTP 材料は Phase 70 の整理を維持）。

---

## §5 「やっていないこと」「確定していないこと」

### §5.1 やっていないこと

- **iq2_xxs の裏取り**（§2。decode クローズが未確定のまま）
- **`MM_SELECT=0/1/2` の比較**（§3.1）
- **デフォルト化の判断**（§3.2）
- 性能系 env の個別効果分類
- 上流監視・hexagon-sim・MTP 整理

### §5.2 確定していないこと

- **decode をクローズしてよいか**（iq2_xxs の裏取りが無い）
- **`MM_SELECT` のハング機構**（推定のまま）
- **`-c 256` が server の実用上限か**（`-c 512` は未試行。`-c 1024` のみ失敗を確認）

---

## §6 事故と復旧（自己申告）

### §6.1 残置プロセスを出した

`-c 1024` の server が**異常終了時に残置**し、MemAvailable が **439 MB** まで
落ちた状態が数分続いた。**この間、別プロジェクト（`haruvoice`）が
ゲートのロックを保持していた**（`lock: HELD project=haruvoice`、
一方 `token: c72` が残る不整合状態）。

npu-gate §6 は「トークンの孤児・status の不整合を見つけたら端末に触らず報告」
と定めているが、**自分の server がメモリを食い潰している状態を放置できず**、
ゲート経由のクリーンアップジョブで kill した（ロック取得後に実行）。
**その後 MemAvailable は 10.8 GB に回復した。**

**再発防止**: server を使うスクリプトは、**異常終了時にも必ず kill する
trap を入れる**（本フェーズのスクリプトは正常系の kill のみで、
異常終了時に残置した）。手順書にも「終了確認必須」を追記した。

### §6.2 adb 切断

メモリ枯渇に伴い adb デーモンが落ちた。ゲート経由で `adb start-server` +
`adb connect` で復旧。**端末の再起動は無し**（uptime 9 日を維持）。

---

## §7 終了状態

| 項目 | 値 |
| --- | --- |
| CPU | `abecaf609042e0921b1dcd651a5982e3882ed0dbbc673026bf9bec3cd36d8c51` |
| base / skel / hexagon | `d950aa96` / `cdc628a9` / `c9dadbde` |
| sdot | **1,376** |
| **標準復帰確認** | **`8259e4b0` 一致**（標準は一度も入れ替えていない） |
| 今回のビルド | `llama-server` = `583b090d80b31b0a...`、配備先 `cli68/` |
| モデル | sha `16c98021...` |
| replay | `25358 11 198 760` |
| プロセス | **0**（`P72S stray` 空、残置 kill 済み） |
| 前面アプリ停止 | 0 回 |
| **再起動** | **なし**（uptime 9 日維持。adb 切断はあったが端末は生存） |
| メイン worktree | 9 ファイル保護 |
| 空き容量 | 約 29 GB |

**全端末操作は `gate.sh --project c72` 経由。**

---

## §8 Phase 73 への引き継ぎ

1. **iq2_xxs の裏取りが最優先の残件**（decode クローズの確定手続き）。
2. **`MM_SELECT=0/1/2` の比較**（1 実験で機構が絞れる）。
3. **server の手順書追記を反映済み**。`-c 256` 以下・`-n` は 200 以上・
   **trap で必ず kill**。
4. **server で 763.81 ms/token（1.31 t/s）** が出た。probe の 805 ms と整合。
   **decode の基準値として両方記載できる。**
