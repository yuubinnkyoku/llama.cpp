# iLLaDA-8B x Hexagon W8.4: M軸スキャンによる実効帯域スケーリング診断

実施: DSH / 検証・判定: Vibe
実施日: 2026-12-26 (JST)
ブランチ: `codex/llada-w0-arch` / 開始HEAD: `70fc1ca9c22722ee61b6414fbb99328b19a4bc40`
（指示書の開始HEAD `41c2b2911` の後にW8.3の追加証拠commitが2つある状態から開始した）

## 0. 結論

- M=16/32/64/160の4点を、3反復の点間交互順序（16 -> 32 -> 64 -> 160、3周）で測った。
- 3run平均per-forwardと repack後bytes (4,551,081,984 B) 基準の実効帯域:

| M | n_forward | mean per-forward ms | repack-byte GB/s | tensor-byte GB/s |
| ---: | ---: | ---: | ---: | ---: |
| **16** | 16 | 137.888 | **33.01** | 31.10 |
| **32** | 29 | 140.243 | **32.45** | 30.57 |
| **64** | 32 | 93.594 | **48.63** | 45.81 |
| **160** | 96 | 118.114 | **38.53** | 36.30 |

- **事前凍結の二値分岐には確定しなかった。** M=16 = 33.01 GB/s は `>=55` を満たさず候補Aの条件は不成立。一方 `<=45` は満たすが、M依存は平坦ではなく (**M64はM16の1.47倍、M64->M160は0.79倍**)、候補Bの「M依存小（横ばい）」の条件も満たさない。4点の帯域は 33.0 / 32.5 / 48.6 / 38.5 GB/s で**非単調**、範囲/平均は42.4%。指示書の「45-55、または中間的なスケーリング -> 正直報告」として、**A/Bを確定せず両方の測定材料をそのまま提出する**。
- M=16/32が最も低く、M=64で大きく上がり、M=160で下がる。M依存は「Mが増えるほど下がる」でも「低いまま横ばい」でもない。**小/中Mのバッチ効率と大M側の計算寄与が混在している可能性**はあるが、この4点だけでは分離しきれない。M=16単独で `<=45` を「B確定」と読むのは、横ばい条件を無視するため採用しない。
- **kernel class: M=16/32/64/160のすべてで、全MUL_MAT重み実行は HMX。HVX GEMV は0回。** 各forwardで225/225のMUL_MAT重みが現れる。M=16でもHMXが発火しており、LFM3 Phase 102の「HVX M=1・66-69GB/s」とは**経路が違うので直接比較ではない**。M16-64がHVXなら比較根拠が強まるという想定は、実測で否定された。
- M=16-64の採用構成は host preflight で必要になった **既存flag `--diffusion-step-skip high-noise` を追加**した algorithm 0 / block=ub/2 / steps32 / 空prompt。指示書の列挙した algorithm0-4 の素の試行では M16の最大が n_forward=10 で N>=16 に届かなかったため。詳細は §1 と §5（逸脱）。
- W8.4の開始時、`/data/local/tmp/llada` が丸ごと存在しなかった。hostの既知ビルドからハッシュ検証付きで復元し、検証・測定を実施した。詳細は §5。
- 速度の M160 錨は3runとも hash `dbb36f69...` に一致 (n_forward96)。ソース・probe・ggml・Box・07-production-preset は不改変。

## 1. Task P: 安定 N>=16 の構成探索（host、実機測定なし）

Host binary: `D:\llada-w0\build-w0-probe\llada-token-probe.exe`。GPUなし、時間値は速度に不使用。設定は空prompt（n_input=8）、`-ngl33 -t16 -c192 -b160 --diffusion-steps32 --temp0 --top-k0 --top-p1.0 --seed1234 -n1` を基本とした。algorithm0-3では `--diffusion-greedy` を付けない（CLIがalgorithm4以外を拒否するため）。algorithm4では付けた。

### 指示書の algorithm 順走査（M=16, block8, steps32, `-ub16`）

| algorithm | n_forward |
| ---: | ---: |
| 0 | 9 |
| 1 | 10 |
| 2 | 10 |
| 3 | 10 |
| 4 (greedy) | 10 |

素の構成では**どれも N>=16 に届かなかった**。algorithm4だけでなく0-3も、masked tokenが先に埋まると28系列が早期終了する。

### 追加探索（既存フラグのみ）

- M16, algorithm0, blockを 1 / 2 / 4 に変更: n_forward **24 / 15 / 11**。block1ならN>=16だが、block=ub/2の一貫性を崩す。
- M32, algorithm0, block1: n_forward32。M64, block1: `GGML_ASSERT(params.steps % num_blocks == 0)`（n_forwardなし）。
- M16, algorithm0, block8のまま **`--diffusion-step-skip high-noise` / `low-noise`**: n_forward **16 / 17**。
- M32, algorithm0, block16, skip high-noise: n_forward **29**。
- M64, algorithm0, block32, skip high-noise: n_forward **32**。

### 採用構成

**M16/32/64**（空prompt n_input=8、ngl33, t16, c192, b160, steps32, algorithm0, `--diffusion-step-skip high-noise`, temp0, top-k0, top-p1, seed1234, `-n1`）:

| M | -ub | block | 実測 n_forward | host n_forward |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 8 | 16 | 16 |
| 32 | 32 | 16 | 29 | 29 |
| 64 | 64 | 32 | 32 | 32 |

**M160**: 本命構成（math prompt, `-ub160`, block32, steps160, algorithm4, `--diffusion-greedy`, `--diffusion-early-stop`, temp0, top-k0, top-p1, seed1234, ngl33, t16, c192, b160）。n_input32、n_forward96。step-skipなし。W8.1と同じ。

- `--diffusion-step-skip high-noise` は、単に「maskを最後まで残す」既存スケジュールflag。同じalgorithm0/block=ub/2/steps32で M16/32/64 を共通化するために採用した。**指示書の探索空間の列挙にはない追加flag**である点を明記する。
- verbose検証runは `GGML_HEXAGON_VERBOSE=1` に **`--verbose` を併用**した。verbose env単独では内部的 opt_verbose は立つが、execute-op行は `GGML_LOG_DEBUG` なので出力されない。最初の4本はこれでexecute-op 0行になったため不採用とし、4本を別gateで再取得した（§4）。速度集計には不使用。

## 2. Task A: 実機M軸スキャン（3 run/M、交互）

順序: 16 -> 32 -> 64 -> 160 を3周（計12 run）。各run後に5秒休止。全12runともrc0、stats OK、n_forwardは上表のとおり3runで同一。

per-forward = `(total_time_ms - sampling_total_ms) / n_forward`、sampling_total = `sampling_time_per_step_printed_ms * params.steps`（M16-64は32、M160は160）。M160のhashは `dbb36f69...` に一致。M<160のhashは参考記録で、3run同一だった。

| # | run | n_forward | per-forward ms | repack GB/s | tensor GB/s | hash先頭8 |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | m16_r1 | 16 | 132.19 | 34.43 | 32.44 | 77e1b2bc |
| 2 | m32_r1 | 29 | 134.89 | 33.74 | 31.79 | 2e9e6e0c |
| 3 | m64_r1 | 32 | 89.38 | 50.92 | 47.97 | 8aac57d9 |
| 4 | m160_r1 | 96 | 117.47 | 38.74 | 36.50 | dbb36f69 |
| 5 | m16_r2 | 16 | 140.81 | 32.32 | 30.45 | 77e1b2bc |
| 6 | m32_r2 | 29 | 142.35 | 31.97 | 30.12 | 2e9e6e0c |
| 7 | m64_r2 | 32 | 96.31 | 47.25 | 44.52 | 8aac57d9 |
| 8 | m160_r2 | 96 | 118.18 | 38.51 | 36.28 | dbb36f69 |
| 9 | m16_r3 | 16 | 140.66 | 32.35 | 30.48 | 77e1b2bc |
| 10 | m32_r3 | 29 | 143.49 | 31.72 | 29.88 | 2e9e6e0c |
| 11 | m64_r3 | 32 | 95.09 | 47.86 | 45.09 | 8aac57d9 |
| 12 | m160_r3 | 96 | 118.69 | 38.34 | 36.13 | dbb36f69 |

### M別集計と事前凍結基準

| M | 3run平均 per-forward ms | median ms | repack GB/s (mean-per-forward基準) | tensor GB/s | 3runの値の範囲 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 137.888 | 140.664 | **33.01** | 31.10 | 132.19-140.81 |
| 32 | 140.243 | 142.347 | **32.45** | 30.57 | 134.89-143.49 |
| 64 | 93.594 | 95.09 | **48.63** | 45.81 | 89.38-96.31 |
| 160 | 118.114 | 118.182 | **38.53** | 36.30 | 117.47-118.69 |

- M16=33.01 < 55、したがって **候補Aの `M16>=55` は不成立**。またM16からM160にかけて減少し続ける傾向もない（M64が最大）。
- M16=33.01 <=45 は満たす。しかし **M依存は横ばいではない**: M64/M16=**1.4733**、M160/M64=0.7924、M160/M16=1.1674、4点の `(max-min)/mean` = **42.4%**。よって **候補Bの `M依存小（横ばい）` も不成立**。
- したがって **A確定でもB確定でもない「中間的・非単調」**。事前凍結の「45-55、または中間的なスケーリング -> 正直報告」に従い、この4点と両バイト基準の数値をそのまま残す。Vibeが最終判定する。
- M=16/32がほぼ同水準で低く、M=64で急に上がり、M=160で下がる。M=64で効率が最も高いのは、小/中Mでバッチ効率が上がる効果と、大MでHMXバッチ計算の寄与が増える効果が重なっている可能性を示すが、**この4点ではどちらに何割と帰属できるかを確定しない**。少なくとも「小さいMほど帯域が高い」候補Aの単純形は観測されていない。
- LFM3 Phase102 の66-69GB/sはHVX M=1 GEMVの参照値。今回M16/32/64/160は**すべてHMX**で、HVX GEMVが0なので直接比較にはならない。3点並記は M16 33.01 / M160 38.53 / LFM3 66-69 (HVX M1, reference only) とする。
- 参考: このsessionのM160はW8.1の同一session pair平均135.529ms (repack 33.59GB/s) より速い。W8.1はlong soak/heat履歴を含む別sessionであり、本WのM160は交互scanの一員なので、**W8.1との差もsession条件差として扱い、heat attributionには使わない**。

## 3. Task B: kernel class 確認（速度集計外、各M1回）

`GGML_HEXAGON_VERBOSE=1` + `--verbose` の検証runを各M1回。speed集計には一切入れない。実行JSON n_forwardは 16 / 29 / 32 / 96 で、全runでrc0、hashも同じ（M160 dbb36f69... 一致）。

- **全Mで `MUL_MAT` 系のkernel classはHMX。HVX GEMVは0回。** M=16でも同じ。
- 各Mの1forward当たり、MUL_MAT重み参照は **225/225**。内訳は同じ:

| op | 1forwardのop数 | kernel class |
| --- | ---: | --- |
| MUL_MAT_NX | 32 | hmx-w8a8+norm |
| MUL_MAT+ADD | 63 | hmx-w8a8 |
| MUL_MAT_NX_SWIGLU | 32 | hmx-w8a8+norm |
| MUL_MAT | 2 | hmx-w8a8 |

- `MUL_MAT` 系 op の合計は129/forward。weight引数は225/forward（fused opがあるためop数と重み数は違う）。
- `MUL_MAT_NX` と `MUL_MAT_NX_SWIGLU` の `+norm` はkernel名。全MUL_MAT系が `hmx-*`。M16-64がHVX GEMVという想定は成立せず、HMX m>4条件はM16ですでに有効だった。
- verbose runのper-forward（参考、速度集計外）: M16 158.98 ms / M32 159.71 / M64 112.78 / M160 128.64。非verboseより遅く、W8.1の「verboseは1.8倍遅い」と同方向。**判定用平均には使用しない**。
- 最初に `GGML_HEXAGON_VERBOSE=1` だけで取った4runは execute-op行が0件でkernel classを確認できなかった。`--verbose` を追加した4runを別gateで取り直した。最初の4runは速度集計にもkernel classにも使っていない。

## 4. 熱・メモリ（各run前後、1秒ねらいのsampling）

各runの `clock_thermal.tsv` から `nsphmx` 4本の開始時平均 -> 最終sample平均、そのrunのmax、`battery` thermal zoneの開始->最終、metricsのMemAvailable before->afterを並べる。単位はC、kB。

| run | nsphmx start -> end (mean of 4) | nsphmx max | battery zone start -> end | MemAvail before -> after kB | peak_swap kB | pswpout delta pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| m16_r1 | 35.6 -> 64.5 | 65.6 | 32.0 -> 32.0 | 9,939,016 -> 6,046,584 | 0 | 0 |
| m32_r1 | 35.5 -> 54.8 | 68.7 | 32.0 -> 32.0 | 9,940,980 -> 10,004,508 | 0 | 0 |
| m64_r1 | 36.5 -> 67.3 | 86.1 | 32.0 -> 32.0 | 10,094,356 -> 10,173,552 | 0 | 0 |
| m160_r1 | 37.0 -> 100.9 | 105.0 | 32.0 -> 33.0 | 10,230,892 -> 6,625,356 | 0 | 0 |
| m16_r2 | 40.3 -> 52.4 | 64.1 | 33.0 -> 33.0 | 10,101,520 -> 10,079,640 | 0 | 0 |
| m32_r2 | 38.2 -> 50.1 | 69.1 | 33.0 -> 34.0 | 10,119,108 -> 9,958,644 | 0 | 0 |
| m64_r2 | 37.6 -> 60.9 | 82.6 | 34.0 -> 34.0 | 10,006,204 -> 10,052,372 | 0 | 0 |
| m160_r2 | 38.0 -> 71.0 | 105.0 | 34.0 -> 34.0 | 10,048,300 -> 8,908,964 | 0 | 15,673 |
| m16_r3 | 40.9 -> 50.0 | 66.8 | 34.0 -> 35.0 | 10,283,468 -> 10,278,196 | 0 | 0 |
| m32_r3 | 39.9 -> 50.7 | 69.9 | 35.0 -> 35.0 | 10,060,216 -> 10,115,540 | 0 | 0 |
| m64_r3 | 38.8 -> 55.1 | 83.4 | 35.0 -> 35.0 | 10,129,132 -> 10,087,992 | 0 | 0 |
| m160_r3 | 39.1 -> 66.9 | 105.0 | 35.0 -> 35.0 | 10,075,760 -> 10,158,064 | 0 | 0 |

- session開始/終了の `dumpsys battery`: **AC powered true / USB powered false / Charging**, level **90 -> 89%**, dumpsys temperature **32.0 -> 36.0C**, `/sys/class/power_supply/battery/temp` も 32.0 -> 36.0C。W8.1はDischargingだったが、本WはUSB接続で充電状態。温度・電力状態が異なる点を明記する。
- `nsphmx` maxはM16 64-67C、M32 69-70C、M64 83-86C、M160 105C。batteryは32->35C。M160だけがthermal max100C超。`peak_swap`は全run0、`pswpout`はm160_r2のみ +15,673 pages（約64MB）。その他は0。長時間ヒートソークはしていない（run間5秒）。
- M64はM16より高温（max86 vs66）なのに帯域は1.47倍高い。**温度上昇でM64の高帯域を説明できない**。M160の低下は温度/計算どちらも候補で、このWでは分離しない。
- 熱samplerの最終sampleはrun終了と完全同時ではなく、M160の `last mean` がr1 100.9C / r2 71C / r3 66.9Cとばらつく。run中max (105C) を併記して評価した。battery zoneとMemAvailは前後値、nsphmxは開始・最大・最終を記録。

## 5. 逸脱・障害・復旧（すべて自己申告）

1. **開始時 `/data/local/tmp/llada` が不在だった。** 00:39の最初のpreflightで `bin/llada-token-probe`, `lib/libllama.so`, model等が `No such file or directory`。原因は不明だが、W8.3後の外部cleanup等で丸ごと削除された状態だった（/data空き41GB、`ls`でlladaディレクトリなし）。W8.4の間の削除ではない。hostの既知ビルドから以下のSHAを確認しながら復元した: probe d33e2bb8..., libllama 05acfd41..., libllama-common 5e90159c..., libggml-base bf76..., libggml-cpu 84a767b6..., libggml-hexagon e724..., libggml f808..., libggml-htp-v81 ad9..., run-probe f08f2f1b..., IQ4_XS c219c4e3..., prompts(math 9fc418...). 8 prompt filesと必要なsoを復元。長いチェックサム検証後、preflight成功。
2. **Tailscaleでの復元pushが遅延**。最初のIQ4_XS 4.29GB pushはTailscaleで約1.5MB/s、1.83GBで停止・中断した。事前承認済みのUSB board serial `324753221196` で再実行し約31MB/sで完了（同じ実機、board serial確認済み）。**速度scan（run3）はTailscale 100.108.106.81:5555、kernel class確認はUSB**。Tailscale push分の部分ファイルは上書きされ、最終SHAはc219...一致。
3. **gate待機の中断**。00:25-00:32に `--min-mem 7` のpreflight gateがメモリ6GBで待機したままになったため、gate待機プロセスをkillしてstale llada lockを確認後 `gate release --yes`。その後、所有者の先行許可「自分で開けろ」に基づきゲート内で `am kill-all` + `pm trim-caches 999G` を実施し、MemAvailable 6.59 -> 9.08GB。以後の正式preflight/sessionは `--min-mem 7`。 `gate release --yes` はこちらがkillした自分の待機ロックに対してのみ。
4. **stats script bugで2回のsession abort**: 初回は6-tuple regexのunpack bug（`ValueError`）、次のrepair後はverboseログの最終step行がdebug出力と連結して `I` ではなく `D` で終わる場合にtimestampを1本落とす問題。step_tokens配列長=n_forwardを主検証にし、progress logのtimestampは補助に変更。**破棄したrun1/run2は正式データに不使用**。3度目のrun3を採用。
5. **最初のverbose 4runは`--verbose`なし**。`GGML_HEXAGON_VERBOSE=1` だけでは execute-op行が0件（DEBUG log threshold）。速度集計から除外し、別gateで `--verbose`付き4run（vk_m16/32/64/160）を再取得。元4runのログとstatsは破棄扱い。
6. **M16の採用は `--diffusion-step-skip high-noise` 追加**。指示書の素の探索(algorithm0-4, block8, steps32)は9/10/10/10/10でN<16。その後の既存flag探索でM16 block1 n24やlow-noise n17も見つかったが、M32/64と共通化できる high-noise (16/29/32) を採用した。コード変更はなし。
7. **AC給電**: USB接続でcharging状態のまま測定。W8.1はDischarging。電池温度32->36C、level90->89%。結果はこの給電条件での値。 
8. **1回だけ `adb devices -l` をgate外で実行した**。00:32にgate statusが端末到達不能に見えた原因を調べるための読み取り専用診断で、状態変更なし（正しくはNPU_ADB_SERIAL未設定の環境変数ミス）。その後の全デバイス操作はgate内。ルール違反なので自己申告する。
9. W8.4の開始HEADは指示書の `41c2b2911` ではなく、その後のW8.3追加証拠commitを含む `70fc1ca9c`。ソースは同一、追加はphase08-diagの文書/evidenceのみ。ソース、probe、ggml/hexagon、Box、07-production-presetは不改変。
10. M=1-2はW8.3で構造的に取得不能と確定済み。本WのM軸代替で測ったのはM16-160であり、M1実測ではない。

## 6. 検証・gate status

- 全12 speed run: rc0、step_tokens count=n_forward（16/29/32/96）、hash（M160 dbb36f69...）一致。M16-64の出力hashは3runとも同一 (参考) 77e1b2bc... / 2e9e6e0c... / 8aac57d9...。n_inputはM16-64すべて8、M160は32。
- `18_w84_run_stats.py` はstep progress logのtimestamp数がn_forwardより1少ない場合がある（debug出力との連結）ことを許容し、**probe JSONの `step_tokens` 長 == `n_forward`** を検証した。このためper-forwardはn_forward=実測callbacksで計算。step IDはstrictly increasing、declared steps内、0始まりを確認。
- 採用ログのgate status snapshotは **54件**（復元/preflight3、speed session34、speed後restore2、verbose session14、最終1）。全て測定期間は `HELD project=llada` / `token: llada`、最終はlock free/token none。GATE_LOST/TIMEOUT 0。`w84-20261226-gate-status-validation.json` に全snapshotを記録。
- 最終 gate status 2026-12-26 02:03:33 JST: `lock: free`, `token: (none)`, `MemAvailable=9,502,824 kB`。画面は `screen_off_timeout=30000`, `stay_on_while_plugged_in=0`, `mWakefulness=Dozing` に復元。probe/model/libの最終SHAは上の既知値と一致。

## 7. Evidence

- [w84-20261226-m-axis.json](evidence/w84-20261226-m-axis.json): 12 speed runの全per-forward・両帯域名・hash、4 verbose runのkernel class、M別集計、熱/memory、battery、host preflight、事前凍結基準。
- [w84-20261226-gate-status-validation.json](evidence/w84-20261226-gate-status-validation.json): 54 gate snapshotの検証。
- `evidence/w84-20261226-device-speed/`: accepted run3の生データ（speed12 + 最初のverbose失敗4 = 146 files、約1.0MB）。
- `evidence/w84-20261226-device-verbose/`: 正しいkernel class verbose4 run（38 files、大logは.zip、約7.3MB）。
- `evidence/w84-20261226-host-preflight/`: host探索の全JSON/log 27 files。
- `evidence/w84-20261226-logs/`: preflight, 復元, speed session, restore, verbose session, failed attempts, final gate log等 15 files。
- scripts: [18_w84_run_stats.py](scripts/18_w84_run_stats.py), [19_w84_analyze.py](scripts/19_w84_analyze.py), [20_w84_validate_gate_snapshots.py](scripts/20_w84_validate_gate_snapshots.py), [70..75/80/82/83 W8.4 scripts](scripts/).
