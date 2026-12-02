# Phase 76 - consolidation と Ora 2.6bpw 評価

## §0 結論

- **Ora 2.6bpw は見送り（不成立）**。理由は 2 つ:
  1. **down 24 層のうち HTP ID 対応型は 0 層**（17 Q2_0 + 7 NVFP4）。GSQ の 13 層（IQ4_NL）に対し HTP 配置が減る。
  2. **PC PPL 4.8280**（GSQ 4.4309、AD 4.6110 より悪化、+9%）。
- 端末 consolidation は **GATE_LOST（exit 74）で無効**。他プロジェクトがロックを回収したため、測定値を破棄した。再測定が必要。

## §1 Ora 2.6bpw 評価（ステップ 0）

### 取得

- `Inkling-2-Mini-Ora-2.6bpw.gguf` **8,449,059,776 B**（HF から curl で取得、約 28 MB/s）。
- SHA-256 `c301933ae1023faae1831c0fac38b0605a442d23cf98435de5505ab1b1e8bd3b` = **HF の LFS oid と一致**。
- mmproj（642 MB）・dspark（404 MB）は取得せず（指示どおり端末転送しない）。

### テンソル型（gguf-py で 711 テンソル列挙）

型内訳: `BF16 32 / F32 485 / IQ1_M 3 / IQ2_S 3 / IQ2_XXS 18 / IQ3_XXS 3 / IQ4_XS 2 / NVFP4 7 / Q2_0 17 / Q4_K 14 / Q5_K 16 / Q6_K 26 / Q8_0 85`

**down（ffn_down_exps）24 層**:

| 型 | 層数 | HTP ID 対応 |
| --- | --- | --- |
| Q2_0 | 17 | **×（非対応）** |
| NVFP4 | 7 | **×（非対応）** |

- **HTP ID 対応 10 型に該当する層は 0 / 24**。GSQ Q2_K_XL は IQ4_NL 13 層が HTP に載っていたため、Ora に替えると**down は全層 CPU 実行**になる。

**gate/up（ffn_gate_up_exps）24 層**: `IQ2_XXS 18 / IQ1_M 3 / IQ2_S 3`
- いずれも fork の CPU vec_dot で読める型（Phase 74 で IQ1/IQ2 系の読取りを実証済み）。

### PC 実測

- PPL（同一テキスト 2 chunk・ctx 256、n_threads 8）: **Ora 4.8280 ± 0.636** / GSQ 4.4309 / AD 4.6110。
- llama-cli でロード・生成を実証（**`-c 512` 必須**。既定 ctx では context 作成に失敗した）: prompt 6.3 t/s、generation 3.9 t/s。

### 判定

- 指示の判定規則「down 不成立 or PPL 明確悪化 → 見送り記録」に該当。**両方該当**するため見送り。
- 期待していた「MemAvailable +1.3 GB で 11 GiB 窓復活」は、down が全層 CPU になるため decode 速度の面で相殺される可能性が高い。

## §2 端末 consolidation（GATE_LOST で無効）

- `gate with --project inkling2` で cleanup → hash 2 run → decode 4 run → prefill 512 を実行したが、実行中に他プロジェクトがロックを回収し **GATE_LOST（exit 74）**。
- 規則どおり本 run の測定値は**破棄**（hash h2、decode d2〜d4、prefill p1 の値は無効）。
- 参考として観測された事実のみ記録: HTP buffer 3,256.73 MiB、prefill run の swap 314,991 pages（1.20 GiB）。decode run の一部は swap 1.5 GiB 超（1.3M〜1.5M pages）で、メモリ不足下の測定だった。
- 再測定が必要（下記）。

## §3 端末の長期運用観察（参考、GATE_LOST 前の観測）

- uptime 8 日超（再起動なし）。
- `/data` 空き 29 GB。
- 残存 probe なし。
- 変種 lib は `variant-tail` / `variant-iq2` / `variant-f32` / `variant-split` / `variant-diag` が端末に残置（約 40 MB、標準 lib には無影響）。

## §4 次の一手

1. 端末 consolidation の再実行（hash 2 run・decode 4 run 中央値・prefill 512・split timing・64-step 品質）。メモリ窓（10.5 GB 級）が取れる時間帯に `gate with` 1 回で実施。
2. Ora は見送り記録として確定。Phase 77 の載せ替え候補からは外す。
3. 大規模レバー（IQ2F ID dot 再設計・drafting 系）は所有者判断待ち。

## §5 追記（01:55）: consolidation はナイトキューへ

- 2 回目の `gate with --min-mem 10`（10 GiB = 10,485,760 kB）も **GATE_MEM_LOW（exit 76）**。待機中に MemAvailable は 3.48 GB まで低下し、他プロジェクト（haruvoice / hexatrain-d8-diag5）が端末を連続使用していた。
- 対策として **ナイトキューに投入**（新規則の `--min-mem 10`）:
  - `D:\npu-gate\jobs\03-inkling-consolidation.job` → `p76_consolidate.sh`（hash 2 run・decode 4 run・prefill 512・split timing・端末状態）
  - `D:\npu-gate\jobs\04-inkling-quality.job` → `gsq_quality.sh`（64-step 品質ゲート、CPU 参照 vs HTP）
- runner は起動済み（01:52:29）。ジョブ 03 が開始され、メモリ窓待ちの状態。
- 結果は `summary.log`・`done/`・`failed/`・`logs/` で確認できる。

### 注意（GATE_LOST の再発防止）

- 先の consolidation は **GATE_LOST（exit 74）**で無効になった。原因は実行中のロック回収。以後は runner 経由（runner が `--timeout 3600` でロック待ちし、実行中は自身が保持）で行う方が安全。

## §6 追記（22:10）: 夜間ジョブの結果と現在のブロッカー

### 夜間キューの結果（すべて rc=76）

| ジョブ | 結果 | 待機 |
| --- | --- | --- |
| 03-inkling-consolidation（`# npu-mem=10`） | **rc=76 GATE_MEM_LOW** | 3,179 秒 |
| 04-inkling-quality（`# npu-mem=10`） | **rc=76 GATE_MEM_LOW** | 1,823 秒 |

`summary.log`:
```
[2026-12-02 02:45:31] 03-inkling-consolidation  project=inkling2  rc=76  3179s failed(rc=76)
[2026-12-02 03:15:56] 04-inkling-quality        project=inkling2  rc=76  1823s failed(rc=76)
```

### 原因（他プロジェクトの常駐プロセス）

- 02:00〜07:00 の時点で **haruvoice の音声 CLI が 5.97 GB RSS** を保持（PID 5284、`libspeech-cli.so worker ... Haru-4B-Q8_0.gguf`、稼働 5 時間 31 分）。MemTotal 15.6 GB のうち約 6 GB を占有し、10 GiB（10,485,760 kB）の閾値に到達できなかった。
- 22:08 時点では **`libqemu.so` が 3.97 GB RSS**（別プロジェクト、稼働中）。MemAvailable 2.59 GB、SwapFree 6.44 GB まで減少。
- これらは他プロジェクトの正規プロセスであり、**触らず記録のみ**（規則どおり）。

### 22:00 時点の端末・ゲート状態

- adb: 一時的に全エンドポイント消失（`adb devices` 空）。`adb connect 192.168.55.15:5555` で復帰。
- ゲート: 07:04 の当方 run が残したロックが **54,040 秒無応答で自動回収**された（gate.sh の STALE_AUTO 動作、audit.log 記録）。以後の取得は正常。
- 端末: uptime 9 日 21 時間（再起動なし）、`/data` 空き 28 GB、load average 11〜15。

### 補足: Windows 側のリソース枯渇

- 07:00 頃の「正しさのみの consolidation」（relaxed swap guard）は、**Windows 側の `fork: Resource temporarily unavailable`（0xC000026B）と adb デーモン停止**で中断。端末側の失敗ではない。以後、重い連鎖実行は控える。

### 残作業

- consolidation の速度基準（decode 4 run 中央値・prefill 512・split timing）は、端末が 10 GB 級の窓になるまで実施不可。
- hash 再現と 64-step 品質の再確認は、**速度を伴わない正しさ指標**のため relaxed guard で実施可能だが、現在の空き 2.6 GB では HTP 5 GB 級の run は swap 過多で危険。窓待ち。
