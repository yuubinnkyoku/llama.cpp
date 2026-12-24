# iLLaDA-8B x Hexagon W8.1: 熱帰属ヒートソーク + IQ3_S 速度プローブ

実施: DSH / 判定: Vibe
実施日: 2026-12-24 (JST)
ブランチ: `codex/llada-w0-arch` / 開始・終了 HEAD: `c619e77a6507dc8bc89c1c91cbde1175b7677d37`

## 0. 結論

- ソース・probe・ggml・hexagon・conversion・Box・07-production-preset は**不改変**。追加したのは本報告、スクリプト、evidence のみ。
- **Task A**: IQ3_S / IQ3_XXS / IQ2_XS の3型は、`htp_is_tiled_weight_type`、`htp_matmul_check_types`、repack dispatch のすべてに収録されていた。事前に決めた順序により **IQ3_S を選択**。
- **Task B**: BF16 から `llama-quantize` で IQ3_S を作成（imatrixなし）。ファイル SHA256 `acc5640f44a1b638b053b7809443a67dd8196c4e9295643981f4a2163066ab9d`、3,545,333,248 bytes、290 tensors。実型は **IQ3_S 192 / Q4_K 32 / Q6_K 1 / F32 65**、tensor payload 合計 **3,539,075,072 bytes**。225 MUL_MAT 重みは全て HMX tiled 条件内。
- **IQ3_S 事前検証**: 実行された96 forward graph は、全96回が **1 split / HTP0のみ / CPU fallback 0**。96回すべてで225/225の MUL_MAT 重みが HMX kernel で実行された。scheduler log の先頭7件は `graph_reserve` の planning で実行記録が0（そのうち5件の n_tokens=1 plan は ffn_down を CPU に置く）。これは実行 forward ではない。詳細を §3。
- **IQ3_S 線形性**: 同sessionの交互ペアで、平均 per-forward は IQ3_S **381.783 ms**、IQ4_XS **135.529 ms**。実 tensor bytes 基準の平均実効帯域は **9.270 GB/s vs 31.637 GB/s**、比は **0.293**。ペア別でも 0.310、0.276。事前凍結の `<0.7` なので、**型別帯域の壁が大きく、bytes 削減は線形ではない**。量子化軸の利得は強く割り引くべき結果。
- **ヒートソーク**: エラーなしで連続12 run。per-forward は **143.416 -> 150.789 ms**、中央値143.542 ms、最低140.213 ms、最大150.789 ms。最後の3 run は 150.262 / 149.590 / 149.596 ms で **相対spread 0.448%**、全run 130ms超え。最初の8 run平均142.508 -> 最後4 run平均150.059（**+5.30%**）。W8 accepted の114.136 msより **+25.8%**（median比較）、W7の137.307 msより+4.5%。**130ms超えの飽和には達した**が、**厳密な単調増加ではない**（5増/6減、8run目から9run目の段差のあと平坦）。114ms前後の平坦ではないので thermal仮説を弱める材料ではない。ただし温度センサ平均は単調に上がらず、HTP/DDR周波数は W8 同様に読めないため、**clock-level の thermal throttling と断定はできない**。Vibe最終判定用の材料として両方を残す。
- **gate**: 採用 session は1回の `gate with` 内で push -> IQ3_S検証 -> 4-run交互ペア -> 12-runヒートソークを順序どおり完了。受入れ run 毎の前後 snapshot を含む36 snapshot が全て `lock: HELD project=llada` / `token: llada`。GATE_LOST/TIMEOUTなし。最終 gate は `lock: free` / `token: (none)`。
- sdot = **1,120**（libggml-cpu.so の SHA256 は W8/W7 と同じ 84a767b6...）。画面は元値 `screen_off_timeout=30000`, `stay_on_while_plugged_in=0` に復元、最終 `mWakefulness=Dozing`。
- 速度の採用判定、25秒判定、品質判定は行っていない。IQ3_S の出力 text は参考保存のみ（§4）。

## 1. Task A: 型管理3箇所の確認と使用型

| type | htp_is_tiled_weight_type | htp_matmul_check_types (2 branches) | repack dispatch / function | 採用 |
| --- | :---: | :---: | :---: | --- |
| IQ3_S | yes (`htp-repack.h:18`) | 2/2 (`htp-kparams.cpp:1318,1375`) | `repack_iq3_s_tiled` (`htp-repack.cpp:1924-1925`) | **第1候補として採用** |
| IQ3_XXS | yes | 2/2 | `repack_iq3_xxs_tiled` | 未使用 |
| IQ2_XS | yes | 2/2 | `repack_iq2_xs_tiled` | 未使用 |

3型とも3箇所すべてに収録されていたため、指示書の順序 `IQ3_S -> IQ3_XXS -> IQ2_XS` の先頭、**IQ3_S** を使用した。repack のタイルサイズは IQ3_S が 456 B/tile。詳細: [w81-20261224-type-availability.json](evidence/w81-20261224-type-availability.json)。

## 2. Task B: IQ3_S 変換と実型 census

入力: `D:\llada-w0\out\iLLaDA-8B-Instruct-BF16-run1.gguf`（15,236,840,960 bytes）。`D:\llada-w0\build-w0\bin\llama-quantize.exe`（build 13246, commit 904368868）で、imatrixなし・普通の混合型 quantization。

```text
llama-quantize.exe <BF16.gguf> D:\llada-w0\out\w81_quants\iLLaDA-8B-Instruct-IQ3_S-run1.gguf IQ3_S 16
quant size = 3375.12 MiB (3.7180 BPW); quantize time = 437028.66 ms
```

- 変換後ファイル: `D:\llada-w0\out\w81_quants\iLLaDA-8B-Instruct-IQ3_S-run1.gguf`
- SHA256: `acc5640f44a1b638b053b7809443a67dd8196c4e9295643981f4a2163066ab9d`
- file size: **3,545,333,248 bytes**
- tensor 数: 290、tensor payload 合計: **3,539,075,072 bytes**
- 実型構成: **IQ3_S 192 / Q4_K 32 / Q6_K 1 / F32 65**
  - IQ3_S 192: 32 layers x (attn_k, attn_output, attn_q, ffn_down, ffn_gate, ffn_up)
  - Q4_K 32: 全 `blk.*.attn_v.weight`
  - Q6_K 1: `token_embd.weight`（tied output head）
  - F32 65: output_norm 1 + attn_norm 32 + ffn_norm 32（MUL_MAT 重みではない）
- 225 MUL_MAT 重みは全て tiled HMX の型・shape 条件を通る。**tiled HMX 経路外の MUL_MAT 重みは0**。
- `actual bytes` の比: tensor payload で 3,539,075,072 / 4,287,758,336 = **0.82539**、file size で **0.82564**。どちらも約17.5%削減。
- 全290テンソルの明細は [w81-20261224-iq3s-type-census.md](evidence/w81-20261224-iq3s-type-census.md) と [JSON](evidence/w81-20261224-iq3s-type-census.json)。変換 log は [w81-20261224-quantize.log](evidence/w81-20261224-quantize.log)。

## 3. Task C2: IQ3_S 事前検証 run

条件: IQ3_S, math prompt, ngl33, c192, ub160, block32, steps160, alg4, greedy, seed1234, early-stop on、`GGML_HEXAGON_VERBOSE=1 GGML_SCHED_DEBUG=2 --verbose`（速度集計には不使用）。

- 実際に実行された graph は `n_forward=96` と同数。96 graph すべてが **1 split（HTP0）のみ**、node backend は **HTP0 65,376 / CPU 0**（96 x 681 node）。
- 全96 chunk で **225/225 weights が1回ずつ** MUL_MAT 引数にあり、全 MUL_MAT kernel は `hmx-*`。`execute-op` は 40,512 = 96 x 422、全件 `ggml-hex: HTP0 execute-op`。
- kernel classes: `MUL_MAT` = hmx-w8a8 33 + hmx-tiled 1、`MUL_MAT+ADD` = hmx-tiled 63、`MUL_MAT_NX` = hmx-tiled 32、`MUL_MAT_NX_SWIGLU` = hmx-tiled+norm 32（全て per-forward）。
- 型組合せ: `MUL_MAT` は q4_K x f16 32, iq3_s x f16 1, q6_K x f32 1。`MUL_MAT+ADD` は iq3_s 63。`MUL_MAT_NX` は iq3_s x iq3_s x f16 32（**2-way**; IQ4_XS の3-way q/k/v混合とは異なる）。`MUL_MAT_NX_SWIGLU` は iq3_s x iq3_s 32。
- **重要**: scheduler log には合計103 dump がある。うち7件は `graph_reserve` の planning（実行 `execute-op` が0件、順に n_tokens=1,1,1,1,160,1,160）。この7件のうち n_tokens=1 の5件は `blk.*.ffn_down.weight` を CPU plan に置く。これらは実 forward ではなく、実際に実行された96 graph は全て HTP0 / 1 split / CPU0。初回にこの7件を合算した自動validatorが誤って exit 2 を返したため、実行 chunk と graph_reserve を分離するよう検証を修正した（逸脱§6）。判定は**実際に実行された graph について PASS**。
- 検証 JSON: [w81-20261224-iq3s-validation.json](evidence/w81-20261224-iq3s-validation.json)。raw は `w81-20261224-device-run5/` に圧縮保存（§7）。

## 4. Task C3: IQ3_S / IQ4_XS 交互ペア4 run

固定順序: pair1 = IQ3_S -> IQ4_XS、pair2 = IQ4_XS -> IQ3_S。本命引数、debug envなし、probe JSON、1秒ねらい thermal sampling。per-forward は `(total_time_ms - sampling_time_per_step_ms*160) / n_forward`。

| pair | order | IQ3_S per-forward ms | IQ4_XS per-forward ms | IQ3_S 実効帯域 GB/s | IQ4_XS 実効帯域 GB/s | 帯域比 (S/X) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | S -> X | 376.721 | 141.505 | 9.394 | 30.301 | **0.310** |
| 2 | X -> S | 386.844 | 129.553 | 9.149 | 33.097 | **0.276** |
| mean | 2 pairs | **381.783** | **135.529** | **9.270** | **31.637** | **0.293** |

- 平均実効帯域比 = **0.2930**（2 pair の幾何平均 0.2927、file-bytes 基準でもほぼ同じ）。**事前基準 `<0.7` に該当** → 型別帯域の壁が大きく、bytes 削減はほぼ線形とはいえず、量子化軸の利得は割り引く。
- IQ3_S は IQ4_XS より約 **2.82倍** per-forward が長い。bytes が0.825倍なら線形予想は約111.9 ms だが実測381.8 ms。
- IQ4_XS の hash は pair1/pair2 とも `dbb36f69...` 一致。全14 IQ4_XS run（pair2本+heat soak12本）が一致。IQ3_S は 2 本とも hash `0f7e4952412814582d38cb540eb3e06688903a6739349190c252d0f3e3324d7e` で一致（錨なし）。n_forward は全run96。IQ3_S の出力text参考: [w81-20261224-iq3s-texts.md](evidence/w81-20261224-iq3s-texts.md)。**品質は一切判定しない**。
- pair 4 run の per-step min/median（samplingを引いた95区間）と run内 first/last third: pair1 IQ3_S 324.8/374.3ms, +4.0%, nsphmx max103.1C, DDR max73.3C; pair1 IQ4_XS 73.0/138.8ms, -2.2%, 97.3C, 71.4C; pair2 IQ4_XS 103.3/123.0ms, +1.8%, 104.6C, 78.7C; pair2 IQ3_S 333.5/378.3ms, +0.2%, 105.4C, 78.7C。
- 注意: pair の間は IQ3_S の 3.55GB tmpfs が常在し、メモリ/swap の状態が pair 間で完全同一ではない（pair2 の IQ4_XS 前後では swap が増加）。ただし IQ3_S は両pairで376.7/386.8msと大きく、順序をまたいでも約3倍遅い。heat soak は後述のとおり tmpfs を削除した clean 環境で実施。

## 5. Task C4: IQ4_XS ヒートソーク（tmpfs削除後、クールダウンなし）

ペア終了後に `/tmp/iLLaDA-8B-Instruct-IQ3_S.gguf` を削除してメモリを解放し、そのまま IQ4_XS math を連続実行した。開始時 MemAvailable 10,703,608 kB、最低4,581,824 kB、median5,054,156 kB。**swap は soak01 の pswpout +4ページ以外0、peak_swap 0**（pair中の tmpfs メモリ圧の影響を除いた）。

| run | per-forward ms | step min / median ms | first/last third mean % | nsphmx max C | DDR max C |
| --- | ---: | ---: | ---: | ---: | ---: |
| soak01 | 143.416 | 87.6 / 134.1 | -8.6 | 102.3 | 76.0 |
| soak02 | 142.431 | 87.9 / 135.2 | -8.7 | 105.0 | 76.4 |
| soak03 | 140.213 | 90.8 / 130.6 | +24.6 | 104.2 | 76.0 |
| soak04 | 143.668 | 85.5 / 138.0 | +1.1 | 104.6 | 74.5 |
| soak05 | 142.330 | 81.6 / 136.6 | -5.4 | 103.8 | 76.4 |
| soak06 | 142.777 | 85.6 / 139.2 | -1.0 | 104.6 | 76.0 |
| soak07 | 144.124 | 86.3 / 136.7 | +1.8 | 104.2 | 76.0 |
| soak08 | 141.107 | 93.4 / 132.9 | -16.2 | 104.6 | 77.6 |
| soak09 | 150.789 | 76.9 / 145.6 | -3.0 | 101.1 | 72.6 |
| soak10 | 150.262 | 93.6 / 149.1 | -3.3 | 98.4 | 72.6 |
| soak11 | 149.590 | 93.7 / 142.6 | +11.2 | 101.1 | 72.2 |
| soak12 | 149.596 | 86.4 / 146.1 | +0.2 | 98.1 | 71.8 |

- stop条件: 12 run 完了後に評価。最後の3 run 150.262 / 149.590 / 149.596 ms、mean149.816、`(max-min)/mean = 0.448% <= 2%` のため **12 run で停止**（soak_stop_decision.json）。
- first8平均142.508 -> last4平均150.059 = **+5.30%**。first->lastは **+4.31%**、median143.542、min140.213、max150.789。 **全run 130ms超え**。
- 厳密な単調増加は **false**（5 up / 6 down）。8->9 に +9.682ms の段差、その後 149.59-150.26 の平坦。 **「114ms前後で平坦」ではない**。W8 accepted 114.136msに対して medianで **+25.8%**、W7の137.307msに対して +4.5%。**ホット側の床は今回~150msで、~137msではない**。
- **熱指標**: soak中の `nsphmx` 平均は79.2 -> 75.8C（上昇せず）、最大値は98.1-105.0C。`nsphvx` 最大96.1-105.4C、DDR平均66.4-67.9C（最大71.8-77.6C）。battery thermal_zone は43.0 -> 46.0C。**温度センサ平均の単調上昇はない**。HTP/DDR 周波数はW8と同じく読めない。よって **per-forwardの高温飽和は観測したが、それを clock-level thermal throttling と断定する証拠はない**。事前基準の「単調に上昇」は満たさず、Vibeの最終判定に委ねる。
- run内 `first/last third mean %` は上表の通りで、ノイズが大きい（-16%〜+25%）。W8のVibe集計(+5.9%)とは集計式が異なる可能性がある。本Wは、各runのstep callback間隔95個から平均samplingを引いた値の先頭31と末尾31の**算術平均**で計算した（全配列は `w81-20261224-session-analysis.json` の各runの step_interval_adj_ms と stats.json）。このrun内値は停止判定には使っていない。
- 詳細集計: [w81-20261224-session-analysis.json](evidence/w81-20261224-session-analysis.json)。

## 6. Gate status、battery、逸脱

### Gate status

- 採用 session: 21:02:35-21:23:06 JST、`gate with --project llada --min-mem 7` 1回。その中で push -> 検証 -> pair4 -> soak12 の順。
- session log の gate snapshot は **36件**（開始1、検証前後2、16runの前後32、最終1）。全て `lock: HELD project=llada`、`token: llada`。preflight 2件、restore 2件も HELD/token。GATE_LOST/GATE_TIMEOUT は0。検証: [w81-20261224-gate-status-validation.json](evidence/w81-20261224-gate-status-validation.json)。
- 最終 `gate status`: 2026-12-24 21:23:47 JST、`lock: free`、`token: (none)`、`MemAvailable=9,751,248 kB`（[ファイル](evidence/w81-20261224-logs/w81_20261224_2124_gate-status-final.log)）。

### Battery（session開始・終了）

| 時点 | level | 充電状態 | dumpsys temperature | sysfs battery temp | capacity |
| --- | ---: | --- | ---: | ---: | ---: |
| session start (21:02) | 65% | Discharging（AC/USB/wireless false） | 46.0 C (`460`) | 42.0 C (`420`) | 65 |
| session end (21:23) | 56% | Discharging（AC/USB/wireless false） | 46.0 C (`460`) | 46.0 C (`460`) | 56 |

生の充電状態: [start](evidence/w81-20261224-device-run5/w81_20261224_session_start_battery.txt), [end](evidence/w81-20261224-device-run5/w81_20261224_session_end_battery.txt)。「battery温度」は dumpsys の temperature (1/10 C) と /sys/class/power_supply/battery/temp (1/10 C) の両方を記録した（開始時に両者が42/46と差がある）。

### 逸脱・自己申告

1. **ストレージ不足と /tmp 使用**: `/data` は空き約1.0GB のみで 3.55GB の IQ3_S を `/data/local/tmp` に置けなかった。最初の direct push session（20:02開始）は1GBしか空きがないことを確認して中断。採用sessionでは **IQ3_S を `/tmp` tmpfs（7.4GB）に push**して検証・pairを実施し、pair後に削除。soakは IQ4_XSを通常の `/data/local/tmp` から実行。完了後に `/tmp` は0。他プロジェクトのデータは削除していない。
2. **試行の abort**: (a) direct push は空き不足で中断、(b) `run2` は誤った validator（graph_reserve 7件を実行graph扱い）で検証後 exit2、(c) `run3` は IQ4_XS の期待hashにモデルfile SHAを渡す script bug で pair1 後 exit2、(d) `run4` は全run完了したが IQ3_S tmpfs を soak 中も保持して heavy swap が発生したため測定条件を修正し不採用。最終 **run5** は validator/expected-hash修正と「pair後 tmpfs削除」を入れた1 gate session で、push -> 検証 -> pair -> soak12 の完全な順序を走破して exit0。run5を唯一の採用データとする。run2-4の生データも device/w81-iq3s-20261224-run{2,3,4} に残している。
3. **メモリ操作**: W8同様、Vibeの先行回答「自分で開けろ」に基づき事前に `am kill-all`（必要時 `pm trim-caches 999G`も）を実施。採用sessionでは `am kill-all` 後 MemAvailable 9.5-10.7GB。アプリ状態への影響は未評価。直前に他試行・再起動でbattery 65%からの開始になった。
4. **serial**: 最初の接続確認で Tailscale 5555 が不通の瞬間があり、事前承認の USB board serial `324753221196` で接続確認をした（19:45-19:56）。その後 `adb connect 100.108.106.81:5555` が成功し、19:58のpreflight以降の**全正式操作は100.108.106.81:5555**、board serial 324753221196 を確認して実施。接続確認・storage診断・cleanupの管理用gateは `--min-mem7` なし、正式preflight/session/restoreは `--min-mem7`。`--timeout`は不使用。
5. **補助操作**: IQ3_S検証 run は速度集計に不使用。`/tmp` tmpfs は通常の `/data` と別のメモリ backed FS で、pairの absolute speed は W8 の114msと直接比較できない（same-session比較のみ）。soak はtmp file削除後で swap無しを確認した。
6. **sdot**: `llvm-objdump -d --no-show-raw-insn libggml-cpu.so` の `\bsdot\b` 行数 **1,120**、source SHA `84a767b6...`。W8/W7と同じ。詳細 [w81-20261224-sdot.txt](evidence/w81-20261224-sdot.txt)。
7. **変更なし**: src/examples/probe/ggml/hexagon/conversion/Box/07-production-preset は不変。root取得、DCVS/clock書き込み、GUI profiler、冷却操作は実施していない。最終画面は `Dozing`, timeout30000, stay_on0。

## 7. Evidence

主な evidence は `llada-htp/phase08-diag/evidence/`:

- [w81-20261224-type-availability.json](evidence/w81-20261224-type-availability.json)
- [w81-20261224-iq3s-type-census.json](evidence/w81-20261224-iq3s-type-census.json) / [.md](evidence/w81-20261224-iq3s-type-census.md)
- [w81-20261224-quantize.log](evidence/w81-20261224-quantize.log)
- [w81-20261224-iq3s-validation.json](evidence/w81-20261224-iq3s-validation.json)
- [w81-20261224-session-analysis.json](evidence/w81-20261224-session-analysis.json)
- [w81-20261224-gate-status-validation.json](evidence/w81-20261224-gate-status-validation.json)
- [w81-20261224-iq3s-texts.md](evidence/w81-20261224-iq3s-texts.md)
- [w81-20261224-sdot.txt](evidence/w81-20261224-sdot.txt)
- 受入れrun5の全生データ（json/log/metrics/stats、thermal/mem/cpu TSV、battery）: `evidence/w81-20261224-device-run5/`（67MBの検証logはzip化）
- gate log 一式: `evidence/w81-20261224-logs/`
- 試行・ストレージ診断等: `evidence/w81-20261224-attempts.md`
