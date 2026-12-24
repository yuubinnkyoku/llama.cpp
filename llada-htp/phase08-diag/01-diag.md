# iLLaDA-8B x Hexagon W8: 演算器・帯域の診断測定

実施: DSH / 判定: Vibe
開始: 2026-12-23 23:27 JST / 完了: 2026-12-24 17:12 JST
ブランチ: `codex/llada-w0-arch` / 開始・終了 HEAD: `a1f6baf7cda35ac7143a63d21249d4b35125adad`

## 0. 結論

- **ソース変更なし**。`src/`、`examples/`、probe、ggml、hexagon、conversion、Box、07-production-preset.md は不変。コミットしたのは本報告、スクリプト、evidence のみ。
- **A1**: 全290テンソルは F32 65 / IQ4_XS 188 / Q5_K 36 / Q6_K 1。MUL_MAT 重み225個は全て HMX tiled の型・shape 条件を通り、実行時にも225個全てが HMX execute-op に現れた。**HMX tiled 経路外の MUL_MAT 重みは0**。
- **A2**: `07-production-preset.md` には W8 指示書がいう env 一覧はない（`MM_SELECT` も `GGML_HEXAGON_*` も記載なし）。W4.1/W5.1/W7 の probe 実測は `GGML_HEXAGON_*` を設定せず、W6 Box は `GGML_HEXAGON_LIBHTP_DIR` だけ設定した。W8 実測の `/proc/<pid>/environ` にもない。コード既定の **`opt_mm_select=3`**（W8A8 INT HMX）が実効値で、指示書の「既定2」は現 HEAD と一致しない。実行時も全 MUL_MAT が `hmx-w8a8` だった。
- **A3**: `GGML_SCHED_DEBUG=2` の node dump は103回、各回 **681 node、1 split（HTP0）のみ、全 node が HTP0**。**FLASH_ATTN node は各回32個、SOFT_MAX 系 node は0**。
- **A4**: 実行時の融合は成立。`MUL_MAT_NX` 32回/forward（Q=IQ4_XS, K=IQ4_XS, V=Q5_K の3-way）、`MUL_MAT_NX_SWIGLU` 32回/forward（gate/up=IQ4_XS）。この IQ4_XS/Q5_K 混合融合は `htp_mm_hmx_lut_bytes_raw` が両方0で等しいため Phase 82 の判定を通る。225 MUL_MAT 重みを全て被覆。
- **B1**: root 不要のクロックノードは `/sys/class/devfreq`、`/sys/class/kgsl*`、`/sys/kernel/debug/clk*` が読めず、**HTP/DDR クロックの読めるノードは発見できず**。読めたのは CPU cpufreq と thermal のみ。
- **B2**: 本命 IQ4_XS math run は n_forward 96、hash **`dbb36f69...` 一致**。**per-forward 114.136 ms、実効帯域37.62 GB/s**。W7の137.31 ms / 31 GB/sは再現せず、W7のper-run範囲130.55-148.96 msの外側（16.9%短い）。同一条件の無サンプリング対照も114.281 msで、サンプラの影響は-0.13%。
- **判定分岐**: HTP/DDR クロックが読めないため DCVS/電源capかどうかは確認不能。かつ31 GB/sは再現しなかったので「31 GB/sはアクセスペーションパターン床」とも断定しない。**W7との drifts として報告し、DCVS・帯域レーンへの帰属は保留**。
- 速度の採用判定、25秒判定、品質ゲートは実施しない。DCVS/clock 書き込み、root、GUI は不使用。sdot = **1,120**、最終 gate は `lock: free / token: (none)`、画面は元値に復元。

## 1. Task A1: 型 census と HMX tiled 経路

対象: `D:\llada-w0\out\w4_quants\iLLaDA-8B-Instruct-IQ4_XS-run1.gguf`、SHA256 `c219c4e302a153b72ddf1be98a3e72bd907b3147320ba9ab40a90370c1c09346`、4,294,016,512 bytes、290 tensors、tensor payload 合計4,287,758,336 bytes。

| type | 数 | 内訳 | tiled weight type | htp_matmul_check_types | repack | tile |
| --- | ---: | --- | :---: | :---: | :---: | --- |
| F32 | 65 | output_norm 1 + attn_norm 32 + ffn_norm 32 | yes | yes | F32->f16 repack | 1-D norm は shape gate で tiled でない |
| IQ4_XS | 188 | q/k/output 各32、ffn_gate/up 各32、ffn_down 28 (blk.4-31) | yes | yes | `repack_iq4_xs_tiled` | 576 B / tile (IQ4_NL layout) |
| Q5_K | 36 | attn_v 32 + ffn_down 4 (blk.0-3) | yes | yes | `repack_q5_K_tiled` | 768 B / tile |
| Q6_K | 1 | `token_embd.weight` (tied output head) | yes | yes | `repack_q6_K_tiled` | 896 B / tile |

- 役割: MUL_MAT weight **225**（IQ4_XS 188 + Q5_K 36 + Q6_K 1）、非 MUL_MAT の F32 normalization weight **65**。
- `htp_is_tiled_weight_type`（`htp-repack.h:10-24`）、`htp_matmul_check_types`（`htp-kparams.cpp:1282-1401`）、`htp_repack_tensor_tiled` dispatch（`htp-repack.cpp:1879-1968`）の3箇所すべてに、上記4型の収録を確認した。F32 は型一覧には入るが1-D normalization なので `htp_is_tiled_weight_tensor` の `ne[1] > 1` 条件を満たさず、MUL_MAT にもならない。したがって型一覧の有無だけでなく、shape と実グラフでも切り分けた。
- **全ての225 MUL_MAT 重み**が型・shape 前提を満たす。**「tiled HMX 経路外」候補は0**。実行時 `MUL_MAT_NX` / `MUL_MAT_NX_SWIGLU` / `MUL_MAT+ADD` / `MUL_MAT` の引数に225個の重みが各1回/forwardで現れ、全て HTP0 上で `hmx-w8a8` または `hmx-w8a8+norm` として実行された。F32 norm 65個は f32 scale/NORM 側で使われ、HMX 重みではない。
- 全290テンソルの明細（名前・型・shape・nbytes・role・tiled候補）は [w8-20261223-type-census.md](evidence/w8-20261223-type-census.md)、機械可読版は [w8-20261223-type-census.json](evidence/w8-20261223-type-census.json)、ソース引用は [w8-20261223-source-excerpts.md](evidence/w8-20261223-source-excerpts.md)。

## 2. Task A2: env 照合

**指示書の前提と現物の不一致（自己申告）**

- `07-production-preset.md`（現在の HEAD）に環境変数の一覧はない。`MM_SELECT` の記載は0件、`GGML_HEXAGON` の記載は0件。あるのは W4.1 コマンド例の `LD_LIBRARY_PATH=/data/local/tmp/llada/lib` だけ（98行目）。
- source の既定は **`opt_mm_select = 3`**（`ggml-hexagon.cpp:137`、3 = W8A8 INT HMX -> FP16 HMX -> HVX -> CPU）。`docs/backend/snapdragon/README.md` も default 3 と書く。W8 指示書の「既定2=HMX経路」は現 HEAD には一致しない。
- W4.1/W5.1/W7 の probe 実測 runner は phase01 の `run-probe-device.sh` を共有する。同 script は `LD_LIBRARY_PATH` と `LLADA_PROBE_OUT` を export し、caller は `MODEL_PATH` と `CTX` を渡す。W4.1-W7 のスクリプト群には `GGML_HEXAGON_*` / `MM_SELECT` の代入は0件。
- W6 Box の `LladaRunner.kt` はアプリ用に `LLADA_PROBE_OUT`、`LD_LIBRARY_PATH`、`ADSP_LIBRARY_PATH`、`GGML_HEXAGON_LIBHTP_DIR`、`LD_PRELOAD` を設定する。数値チューニング env は設定しない。
- W8 採用サンプリング run の `/proc/<llada-token-probe pid>/environ` を採取。値があるのは `MODEL_PATH`, `CTX=192`, `LD_LIBRARY_PATH=/data/local/tmp/llada/lib`, `LLADA_PROBE_OUT`。`GGML_HEXAGON_*` は0件、`MM_SELECT` は0件。よって CPU 側の W8 既定そのまま **MM_SELECT=3**。実行時 kernel が全 matmul で `hmx-w8a8` だったことも一致する。
- 他の既定（未設定）は `opt_mm_fwht=1` (auto), `opt_fa_select=3`, `opt_opfusion=1`, `opt_oplower=1`, `opt_rt_repack=1`, `opt_power_mode=HTP_POWER_MODE_BURST`, `opt_oppoll=0`, `opt_nhvx=0` (all), `opt_nhmx=1`。
- 詳細は [w8-20261224-env-audit.json](evidence/w8-20261224-env-audit.json)。

## 3. Task A3: GGML_SCHED_DEBUG=2 node dump

実行: 2026-12-24 16:56:52-16:57:53 JST、gate pid 1353、`GGML_SCHED_DEBUG=2 GGML_HEXAGON_VERBOSE=1` と `--verbose` を追加した1回。本命構成（IQ4_XS, ngl33, steps160, ub160, c192, block32, alg4, greedy seed1234, early-stop on）。この debug run は時間測定には使わない。

- scheduler dump **103回**。全回で同じ681個の実行 node の列（node 番号・順序も同一）。node 番号は 0..936 に散在し、view op として印刷されない256番号を含む（scheduler code は view op をスキップする）。**1回あたり split は `## SPLIT #0: HTP0` の1個だけ**。node backend は **70143/70143 が HTP0**（CPU fallback 0）。
- node dump は実行前の op 列（融合前）。1回あたりの op 数:

| op | 数/回 |
| --- | ---: |
| MUL_MAT | 225 |
| RMS_NORM | 65 |
| MUL | 65 |
| ROPE | 64 |
| PAD | 64 |
| CPY | 64 |
| ADD | 64 |
| **FLASH_ATTN** | **32** |
| SWIGLU | 32 |
| GET_ROWS | 4 |
| DUP | 1 |
| SET_ROWS | 1 |

- **attention は FLASH_ATTN が32 node/回（層ごとに1）で存在**。**`SOFT_MAX` を含む softmax 系の node は0**。softmax は FLASH_ATTN に融合されている。attention 周辺には ROPE 64 (q/k, 2/層)、PAD/CPY 各64 (K/V, 2/層)、residual ADD 64 がある。
- 実行側 (`execute-op`) は96 forward ×358 op =34368記録、96塊は全て同一順序。per-forwardの主な内訳: `FLASH_ATTN_EXT` 32, `MUL_MAT_NX` 32, `MUL_MAT_NX_SWIGLU` 32, `MUL_MAT+ADD` 63, `MUL_MAT` 2, `ROPE`64, `PAD`64, `CPY`64, `GET_ROWS`3, `ADD`1, `RMS_NORM+MUL`1。全て `HTP0 execute-op`。
- node dump に `[CPU]` と出る tensor は入力 leaf（`inp_tokens`, mask 等）であり、node backend の CPU fallback ではない。実行 node の backend は全部 HTP0。
- 解析 JSON: [w8-20261224-graphdump-analysis.json](evidence/w8-20261224-graphdump-analysis.json)。生 log は [w8_20261223_graphdump.log.zip](evidence/w8-20261224-device/w8_20261223_graphdump.log.zip)（66 MB を圧縮、5.5 MB）。

## 4. Task A4: 実行時融合の確認

同じ `GGML_HEXAGON_VERBOSE=1` の execute-op 記録から。**判定: 融合は成立している。**

- **`MUL_MAT_NX` 32/forward**: 各層で `attn_q` (IQ4_XS) + `attn_k` (IQ4_XS) + `attn_v` (Q5_K) を一つの3-way HMX op に融合。型列は全32件が `iq4_xs x iq4_xs x q5_K x f16 x f32`。kernel は `hmx-w8a8+norm`。32層ぶん96個の MUL_MAT 重みを覆う。
- **`MUL_MAT_NX_SWIGLU` 32/forward**: 各層の `ffn_gate` + `ffn_up`（両方 IQ4_XS）を融合し SWIGLUまで1 op。全32件が `iq4_xs x iq4_xs x f16 x f32`、`hmx-w8a8+norm`。64個の重みを覆う。
- `MUL_MAT+ADD` 63/forward: 63 Weight（IQ4_XS 59 + Q5_K 4）を `hmx-w8a8` で実行。`MUL_MAT` は2/forward（`blk.31.attn_output.weight` と `token_embd.weight`）、`hmx-w8a8`。合わせて **225/225 の MUL_MAT 重み**を1回/forwardずつ被覆。
- **Phase 82 の `htp_mm_hmx_lut_bytes_raw` 比較について**: `htp_mm_hmx_lut_bytes_raw` は IQ4_XS と Q5_K では default の0を返す（LUT grid 型ではない）。従って `htp_mm_nx_wtypes_compatible` の「同一型でなければ raw LUT 長が等しいこと」の条件は 0==0 で通り、上の QKV 混合融合が実行時に起きている。コードの比較を観測した事実であり、IQ4_XS/Q5_K が lookup table を実際に引くという意味ではない。
- `FLASH_ATTN_EXT` 32/forward は `hmx-f16-pipe`。全 MUL_MAT 実行記録は HVX/scalar ではなく W8A8 HMX。`MUL_MAT_ID` はない。
- 注意: warmup/融合前 graph と実行後の op は別物。A3 の scheduler node は225個の MUL_MAT だが、runtime では 32 NX +32 NX_SWIGLU +63 加算融合 +2 単発に再編される。

## 5. Task B1: root 不要クロックノード列挙（ゲート内）

uid=2000(shell)、uid は root ではない。読み取りのみ。出力は [w8-20261224-logs/w8_20261224_1655_preflight-enumerate-after-free.log](evidence/w8-20261224-logs/w8_20261224_1655_preflight-enumerate-after-free.log)。

| path | test | 結果 |
| --- | --- | --- |
| `/sys/class/devfreq` | `test -r` + `ls` | **no / `ls: Permission denied`** |
| `/sys/class/kgsl`, `/sys/class/kgsl/kgsl-3d0` | `test -r` | no |
| `/sys/kernel/debug` | `test -r` | ディレクトリ自体は yes |
| `/sys/kernel/debug/clk` | ls | **No such file or directory** |
| `/sys/kernel/debug/clk/clk_summary` | ls | **No such file or directory** |
| `/sys/class/thermal` | `test -r` | yes。thermal_zone 0-94（95 zones） |
| `/sys/hwmon` | `test -r` | yes |
| `/sys/devices/platform/soc` | `test -r` | yes、499 entries。maxdepth4 の `freq|clock|vote|hmx|cdsp|hex|dram|llcc` な readable file はヒットなし（`...cdsp.../name` だけが名前一致の false positive） |
| `/sys/class/devfreq/*` | 列挙 | ディレクトリ権限で一覧不能。個別ノード値は取得不能 |
| `/sys/devices/system/cpu/cpu0/cpufreq` | `test -r` | yes -> policy0/6 |

- 読めた CPU cpufreq: policy0 は current 1,324,800 / min 787,200 / max 3,628,800 kHz、policy6 は min=max=current 4,608,000 kHz（取得時）。cpu0 は policy0 の symlink。
- **読めなかった HTP/DDR クロックは「root要・読み取り不能」として記録**。HTP/HVX/HMX/DDR の温度 sensor は `/sys/class/thermal` にあり、`nsphvx-0..3`、`nsphmx-0..3`、`ddr` を sampling 対象にした。root 取得・IC限り書き込み・clock/DVFS 書き込みはしていない。
- 関連の global name hit（hmx/cdsp/dram の sysfs リンク、remoteproc、fastrpc compute-cb 等）は列挙 log に残したが、周波数値ではない。

## 6. Task B2: 採用サンプリング run と per-forward 床の再導出

**採用 run: `w8_20261224_diag_math_1s2`（17:05:21-17:06:05 JST、gate pid1784、rc0）**

構成: IQ4_XS、math prompt、`-ngl 33 -t 16 -c192 -b160 -ub160 --diffusion-block-length 32 --diffusion-steps 160 --diffusion-algorithm 4 --temp 0 --top-k 0 --top-p 1.0 --seed1234 --diffusion-greedy --diffusion-early-stop`。s32 は block_length32 の形式。

| 結果 | 値 |
| --- | ---: |
| n_forward | 96 |
| n_output_tokens | 67（first EOS position 66, block 2） |
| total time | 11,710.63 ms |
| time per step (模型分母160) | 73.19 ms |
| sampling time per step (分母160) | 4.71 ms |
| sampling total = 4.71 x 160 | 753.60 ms |
| forward total = total - sampling | 10,957.03 ms |
| **per-forward (aggregate) = forward total / 96** | **114.136 ms** |
| **実効帯域 (GGUF 4,294,016,512 B / 0.114136 s)** | **37.62 GB/s** |
| 実効帯域 (tensor payload 4,287,758,336 B を使う別表示) | 37.57 GB/s |
| 実効帯域 / 理論84.8 GB/s | 44.4% |

- per-step interval (連続する step callback 間隔95個、平均 sampling 7.85ms/forward を引いた値): **min 103.384 / median 112.138 / max 129.716 ms**（mean 113.538）。そこから出す帯域は min 41.53、median 38.29 GB/s。W7の per-forward は「(internal - sampling_total)/n_forward」の per-run 16値の中央値137.307（range 130.554-148.959）。W8 aggregate 114.136 は W7 中央値の **-16.9%** で W7 の最小より下。
- 従って **137ms / 31GB/s は W7との差異として報告する**。W7 の式と同じ式で W8 を再導出すると 114.136 ms / 37.62 GB/s になり、**31GB/sは再現しない**。W8 の範囲は min/median で 103-112ms 程度、実効帯域 38-42GB/s 程度。
- **サンプラ自身の影響**: 同一条件・同系列の直後 control（`w8_20261224_diag_math_nosample`）は n_forward96、hash同一、total 11,562.97ms、sampling total 592.0ms (3.70 x160)、per-forward114.281ms。サンプリング採用runとの差は **-0.13%**（-0.145ms）。サンプラはこの差を説明しない。そのため「drift」はW7期間との差のまま残り、本Wでは帰属不能。
- **サンプリング cadence**: 最終 accepted run は16 sample、sleep1s + 13 thermal +2 cpufreq read の実測 start-to-start は **1.06-1.20s (median 1.17s)**。厳密な1.000sではない（sleep1に読み出し時間が乗る）。先行2本（`w8_20261224_diag_math`: 6 samples, median3.21s; `_1s`: 10 samples, median1.87s）は cadence 不適合として B2 の採用から除外し、生データは残した。
- MemAvailable: 最初（load前）11,133,652 kB、load後最低5,733,156 kB、active期間（load後）5.73-6.01GB、median5.85GB、unload後11,021,444 kB。
- 温度: 選択した `nsphvx-0..3` 32.8-105.4C、`nsphmx-0..3` 32.4-105.0C、`ddr` 34.7-67.9C（median62.5）、`cpullc-0-0` 36.9-63.8C、`cpullc-1-0` 34.3-79.1C、battery29C。時間は16 sample。HTP/HVX/HMXは高負荷中に100C超だが、これが周波数を決めたかは clock 不読のため不明。
- CPU cpufreq (readable): policy0 は 787,200-3,628,800 kHz（median1,113,600）、policy6 は 883,200-4,608,000 kHz（median3,004,800）。CPU は可変だが HTP/DDR clock の証拠ではない。
- HTP/DDR clock: `ls /sys/class/devfreq: Permission denied`、sample TSV は header のみ（`available=False`）。**「定格より落ちていた」かどうかは判定不能**。したがって事前定義分岐1（DCVS候補）は証拠不足。分岐2はクロック不明に加え31GB/s自体が再現しないので不成立。**分岐3（W7差異）として報告し、帰属は保留**。
- 詳細: [w8-20261224-sampling-analysis.json](evidence/w8-20261224-sampling-analysis.json)。時系列原データは `evidence/w8-20261224-device/w8_20261224_diag_math_1s2_*.tsv`。

## 7. Task B3: 回帰錨

採用 sampling run と control の hash は、W4.1 on math hash **`dbb36f69729a100d5b423803a6d5b21fb5b2ba29887f937962f42604153e2c1a`** と完全一致した（`output_tokens[n_input:]` の SHA256、W4.1 validator と同じ方法）。n_forward96、n_output_tokens67、first_eos_position66、early_stop_block2 も一致。graphdump debug runも同じhashだった。よって診断 run は本命構成どおりであり、W7 prefix-cache 経路ではなく既定 off/early-stop 経路である。

## 8. Gate status と最終状態

- 正式測定の gate は全て `gate with --project llada --min-mem 7 -- <script>`。timeoutなし、token clearなし。
- 受入れrunの gate status snapshot: preflight 2（9.66->10.39GB）、graphdump 4（10.21->11.03GB）、採用sampling 4（10.40->11.01GB）、無サンプルcontrol 4（11.07->10.99GB）、restore 2（11.04->10.48GB）。全16 snapshot が `lock: HELD project=llada` と `token: llada`。`GATE_LOST`/`GATE_TIMEOUT` は0。機械検証: [w8-20261224-gate-status-validation.json](evidence/w8-20261224-gate-status-validation.json)。
- 最終 `gate status` 2026-12-24 17:12:38: `lock: free`, `token: (none)`, `mem: MemAvailable=10,407,536 kB`。ファイル [w8_20261224_1709_gate-status-final.log](evidence/w8-20261224-logs/w8_20261224_1709_gate-status-final.log)。
- 画面は preflight で `screen_off_timeout=30000`, `stay_on_while_plugged_in=0` を `/data/local/tmp/llada/w8_screen_original_20261223.txt` に記録してから 14400000/15 にし、17:08に元値へ復元。最終 `mWakefulness=Dozing`, settings 30000/0。端末ファイル: probe d33e2bb8..., runner f08f2f1b..., libllama 05acfd41..., model c219c4e3...。最終 gate 後に端末への操作はしない。
- `llvm-objdump -d --no-show-raw-insn libggml-cpu.so` の `\bsdot\b` 行数は **1,120**（lib SHA 84a767b6... は W7 と同一、W7 の1,120とも一致）。[w8-20261224-sdot.txt](evidence/w8-20261224-sdot.txt)。

## 9. 逸脱・制約の自己申告

1. **実serialの変更**: 開始時、指定の `100.108.106.81:5555` は接続拒否。`adb devices -l` は同じ NX741J を `100.108.106.81:43697` で示したため、これをゲート内で使用した。夜間に Tailscale が offline (00:39-13:09 JST) になり、再接続後は `:34209` が offline。15:22 に USB 接続の board serial **`324753221196`** が `device` として現れ、以降は全 W8 操作をこの serial で行った。board serial は端末上で確認。Tailscale の当初の `:5555` のままでは実施できていない。
2. **待機**: `--timeout` は不使用。端末到達不能やメモリ不足のため exit76 を多数受けた（w8 log 738件中、GATE_MEM_LOW 718件: 到達不能60s 715、MemAvailable<7GB 3。うち無限再試行loopのファイル707件: 703 offline,2 memlow,2は接続復帰時にこちらがキャンセル）。待機log 707件は git に入れず、D:\llada-w0\logs に残した。詳細 [w8-20261224-wait-history.txt](evidence/w8-20261224-wait-history.txt)。
3. **メモリ解放**: 16:31 に MemAvailable 6.43GBで `--min-mem 7` 待機が進まず、Vibeへ確認。Vibeの回答「自分で開けろ」に基づき、16:32 にゲート内で **`am kill-all` と `pm trim-caches 999G`** を実行した。MemAvailable は 6,432,536 -> 9,879,128 -> 9,940,740 kB。これは測定前の装置状態を変える操作で、所有者許可に基づく。アプリの state 等への影響は未評価。これ以降のタイミングは W7 と同一のバックグラウンド状態ではない。
4. **サンプリング試行**: 1秒間隔を狙った最初の2 runは、多数thermal読みが sleep1に上乗せされ cadence 不適合（median 3.21s, 1.87s）だった。採用runは対象を13 thermalに絞り 1.06-1.20sとした。不適合runも同じhashで、生dataを含む。厳密な1.000sではなく sleep1+読み出し時間。
5. **追加対照**: W8指示は1 runだが、ドリフト帰属のため同一構成の unsampled control を1回追加した。これは品質・採用・25秒判定ではなく、sampler差の分離のためだけに使う。
6. **debug run**: A3/A4 用の1 runは GGML_SCHED_DEBUG=2, GGML_HEXAGON_VERBOSE=1, --verbose を追加した。時間集計には使っていない。
7. **前提の不一致**: 07-production-presetに env 一覧がない、既定 MM_SELECT が2ではなく3、HTP/DDRのクロックノードが読めない。いずれも上文に明記した。net scope は W8 の読み取り診断に限定し、コード/Box/07は不変。
8. **未実施**: R16/R8、品質ゲート、25秒判定、DCVS/perf mode 変更、DMA二重バッファ、prefetch、kernel 改善、root 取得、GUI profiler。HTP/DDR clock が読めないため DCVS分岐は確定していない。
9. **gate の適用範囲**: 接続確認、接続復旧、メモリ解放の3種の管理用ゲートは `--min-mem 7` なしで行った。`--min-mem 7` は preflight、graphdump、sampling 各試行、control、restore の全正式操作に付けた。`gate.sh status` の直接実行は報告用の gate 自身の参照であり、測定のための adb 操作ではない。

## 10. Evidence index

- 型 census: [w8-20261223-type-census.json](evidence/w8-20261223-type-census.json), [md](evidence/w8-20261223-type-census.md)
- env: [w8-20261224-env-audit.json](evidence/w8-20261224-env-audit.json)
- graph dump 解析: [w8-20261224-graphdump-analysis.json](evidence/w8-20261224-graphdump-analysis.json)
- sampling 解析: [w8-20261224-sampling-analysis.json](evidence/w8-20261224-sampling-analysis.json)
- gate snapshot 検証: [w8-20261224-gate-status-validation.json](evidence/w8-20261224-gate-status-validation.json)
- 生 device 結果（graphdump、sampling各試行、control、環境）: [w8-20261224-device](evidence/w8-20261224-device/)
- gate logs: [w8-20261224-logs](evidence/w8-20261224-logs/)
- source excerpt: [w8-20261223-source-excerpts.md](evidence/w8-20261223-source-excerpts.md)
- sdot: [w8-20261224-sdot.txt](evidence/w8-20261224-sdot.txt)
- wait history: [w8-20261224-wait-history.txt](evidence/w8-20261224-wait-history.txt)
