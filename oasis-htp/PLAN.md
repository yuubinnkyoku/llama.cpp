# Oasis 500M x Hexagon HTP 計画地図

このファイルはプロジェクト全体の地図。Phase が進んだら「現在地」だけを更新する。
Phase ごとの指示書は差分のみを Canvas 化する。測定規約と端末操作の規則は
`gate.sh` と Skill npu-gate の §0 条文をそのまま適用する (本ファイルには複製しない)。

## ゴールと判断基準

- ゴール: 端末上でアクション条件付きフレーム生成が自己回帰的に続き、参照実装と数値等価であること。
- 判断基準: 1 フレームあたりの所要時間を基準値として確定し、内訳
  (matmul / attention / VAE / split 境界 / ホスト側) で次の一手を決める。
- fps 目標は Phase 5 の実測まで置かない。当て推量の目標値を先に置かない。
- ボトルネック順序の判断材料は Phase 0 の計算量モデル (phase00-spec/04-cost-model.md)。

## 前提

- リポジトリ: yuubinnkyoku/llama.cpp (fork)。ブランチは `codex/wNN-<topic>`。
  27B / Inkling2 の標準バイナリと常用構成には触れない。
- モデル: `Etched/oasis-500m` (DiT `oasis500m.safetensors` + ViT VAE `vit-l-20.safetensors`)。
  HF は条件同意ゲート付きなので取得は所有者が手動で行う。
- 参照コード: `etched-ai/open-oasis` の公開リポジトリは 404。同等の MIT コードが
  HF Space `tree3po/oasis-game` の `open_oasis_master/` に保存されている (Phase 0 で確認済み)。
- 実装の参考: stable-diffusion.cpp (denoise ループと scheduler)、llama.cpp の clip/im2col、
  minWM (蒸留レシピ)。

## Phase 一覧と現在地

| Phase | 内容 | ブランチ | 状態 |
|---|---|---|---|
| 0 | 仕様確定 + 参照値設計 (PC のみ) | `codex/w0-spec` | 仕様/op 表/graph 判断は完了。参照 harness はベンダーループと bit 一致で再現性確認済み。実重みの参照 hash のみゲート待ち |
| 1 | GGUF 化 + ggml graph 実装 (PC) | `codex/w1-ggml` | DiT と VAE (encode/decode) が参照一致 (f32 DiT 1.4e-06 / VAE 2.8e-06)。rollout -> フレームも PSNR 126 dB / SSIM 1.0000000。残りは実重みとライセンス、ゲートの再凍結 |
| 2 | 端末 CPU 動作 + 1 フレーム基準値 | `codex/w2-device` | **PASS (W2a + W2b)**。実重みで 100 step x 2 frame が端末で参照と 124 dB 一致、2 run ビット一致。本番設定の 1 frame = DiT 345 s + VAE 3.1 s。ゲートは実重みで再凍結済み |
| 3 | HTP オフロード (matmul -> attention) | `codex/w3-htp` | **完了 (negative)**。内訳は matmul 83.5% (8 スレッド) / 90.9% (1 スレッド)。HTP matmul は f32 ゲートに PASS (rel 3.3e-06、画素 124.6 dB) だが本番 100 step で 1.47 倍遅い。切替 1 回あたり約 21 ms が支配的で、op 単位のオフロードは成立しない。attention (Task C) は同じ理由で不成立 |
| 4 | 切替コストの解剖と HTP 再判定 | `codex/w4-switchcost` | **PASS (positive)**。W3 の「切替 1 回 21 ms」は切替ではなく、CLI が CPU バックエンドにスレッドプールを渡していないことによる graph ごとのプール生成 (実測 13.8 ms/segment)。プロセスで 1 つのプールにすると HTP アームは 1597 ms/forward で CPU アーム 2525 ms に勝つ (1.61 倍)。HTP の dispatch 自体は 0.09-0.14 ms |
| 5 | 量子化 matmul (32x4 資産) で DSP 56% を削る | `codex/w5-quant` | **本番 A/B と継続測定 (8 frame 自己回帰 / q8) 完了、採用判定待ち**。mix-q6 は 2 frame で 1.68 倍、8 frame で 1.85-1.96 倍 (DSP 1128.1 -> 426.6 ms)。画素は 2 frame 47.329 dB、8 frame の q6 対 f32 は f01 48.958 -> f07 36.806 dB と単調に開く (2 run 完全一致)。q8 混成は 2 frame 56.384 dB・速度は q6 と同等、8 frame は 53.014 -> 39.487 dB。f32 は 124.610 dB。判定基準 1 (横ばい 45 dB) と 2 (q8 安定) は不成立 |
| 6 | Box アプリ化 (案A: CLI 同梱ラッパー) | `codex/w6-app` | **完了 (8 frame bit 一致)。** APK に `liboasis_cli.so` (md5 91d6eb61) と自前 skel を同梱し、HTP skel は assets から `filesDir/oasis/htp` へ展開。CLI に出力専用 2 フラグ (`--progress` / `--frame-stream`) を追加 (host で frame hash 不変を 3 通り確認)。アプリ内 8 frame x 100 step は W5 タスク D f32 と全 8 ハッシュ一致 (f00 200c66cd ... f07 a42deaa7)、DiT 合計 64.0 分 (W5 59.5 分の 1.08 倍)、MemAvailable 最小 3.53 GB、VmSwap 0。速度は weights を外部 (FUSE) に置くと 12 倍遅くなるため、アプリが `filesDir` へ 1 回コピーする |
| 8 | DSP f32 gemm の効率診断と改善プロトタイプ | `codex/w8-gemm` | **診断完了 + プロトタイプは negative。** DSP profile で matmul は forward の 66% (19642/29680 ms)、支配形状は k=1024/n=4096 35%、k=4096/n=1024 30%、k=1024/n=3072 26%。レートは 108-127 flops/cycle で m=288-1152 に対して平坦、重みストリーム 0.34-0.55 GB/s = 帯域律速ではない。W7 の「ピーク 855 GFLOPS の 40-47%」は誤りで、HVX に f32 FMA が無いため真の上限は 256 flops/cycle (命令ミックス込みで 171)、実効はその 63-74%。2x4 タイルのプロトタイプは 0.99 倍で勝ち無し (load 律速の仮説は否定)。次の候補はトークンペア間の重み再読みをレジスタに保持するループ再構成 |
| 9 | PMU 計測で issue stall の正体特定とピンポイント修正 | `codex/w9-gemm` | **PASS (1.277 倍、1.2 倍線超え)。** PMU 8 カウンタを op 単位で取得。VTCM_OUTSTANDING は 0.11 cycle/cycle でメモリ待ちではなく、HVX_ACTIVE は全形状で 3.96 と平坦 = ループ内で発行律速。skel の逆アセンブルで 2x2 のループは K ベクトルあたり **20 命令** (load 4 + vmpy 4 + vadd 4 + vconv 8) と判明。この ISA の f32 乗算は qf32 を返すため sf32 へ戻す変換が 1 命令ずつ増えていた (単体コンパイルで確認)。仮説は qf32 のまま累算し変換を出力ごとに 1 回へ。`GGML_HEXAGON_MM_F32_QF32=1` の env ゲートで 3 カーネル、交互 2 巡のペア中央値 1.293 / 1.269 (合計 1.277)、7 window 合計 1.259 / 1.244。画素は base と qf32 で **bit 一致** (200c66cd / e06f7ff6 / 4bb9cf78 = W7 shared 表)、qf32 単独 2 run も同 hash |
| 10 | qf32 カーネルの本番長さ検証 (8 frame を 2 run) | `codex/w9-gemm` | **PASS (出力は bit 一致 x 2 run、速度は条件付き)。** 同一ゲート内で 8 frame 100 step を 2 回、47.6 分と 46.4 分で完走。8 frame の hash は 2 run で同一かつ W7 shared 表と完全一致 (device md5 と pull 後 md5 も一致)。DiT は 2807.0 s / 2737.8 s で W7 記録 3040.8 s に対し 1.083 倍 / 1.111 倍、窓毎は 1.04-1.22 倍で f05-f07 は 1.1 倍未満。クロック中央値は両夜とも 1114/768 MHz で補正 1.000。同夜の対照 (base vs qf32 の c ペア 1.291 倍、7 window の d ペア中央値 1.385 倍、binary ペアで今夜の device/build が 1.04-1.06 倍遅い) から本番 basis の実効は 1.16-1.22 倍で、予測 1.18 倍と一致。採用判断は Vibe |
| 7.3 | 夜間窓のアプリ run 1 回 (shared-on) | `codex/w9-gemm` | **kill 経路でクローズ。** 03:17 開始、充電中 (AC true, 26.0 C)、画面 Awake で 29.7 分走り、f00-f04 の 5 枚が W7 shared 表と完全一致。03:46:56 に `com.zte.thermald` がランチャーと 17 ms 差で強制停止し、day/night 仮説は否定 (夜も同じ sweep)。充電中の生存は 4.9-16.6 分 (日中) に対し 29.7 分。Box は W6 構成 `8909068` のまま、shared-on の変更は破棄。残る条件は充電器ではなくバッテリでの夜間 run で、実施判断は Vibe |
| 7.4 | バッテリ駆動のアプリ run 1 回 (shared-on) | `codex/w9-gemm` | **kill 経路でクローズ (5/8 一致、バッテリでも thermald 停止)。** 12:51:36 開始 (AC powered false / level 79 / 31.0 C / 画面 Awake 1 Hz watchdog)、v53 debug shared APK d95e84ce。f00-f04 の 5 枚が W7 shared 表と完全一致、13:14:26.940 に `com.zte.thermald` が強制停止 (22.8 分、f05 step 11)。温度: skin max 54.7 (W7.3 kill 51.7 を上回る)、cpu0 zone 103.5 (104.3)、vector core 103.1 (104.2)、battery 51.0 (48.0)。バッテリでも kill で充電直接説も否定、熱しきい値説も「上回れば完走」は不支持。setup 1-4 は invalid (APK 版競合 52/53、wake 10 s 間隔による ANR)、run5 が有効。Box 変更は破棄、v53 release APK を復元。判定は Vibe |

| 7 | 順方向の内訳と高速化 (配置 / バッファ) | `codex/w7-speed` | **PASS。** T=8 の順方向は DSP gemm 69% / ホスト 31% で、両エンジンは重ならない。DSP に elementwise も渡す案 (65 run) は 2 frame で 3.0 倍遅い (DSP の elementwise は約 640 MB/s、CPU 8 スレッドは約 10 GB/s)。採用は activation を HTP 共有バッファに置く案のみ: コピーが消えて 2 frame 1.10 倍、8 frame 1.23 倍 (DiT 62.5 -> 50.7 分)。画素は f32 アームに対し 130.8 dB (max 3.1e-05)、8 bit では全フレーム 1 段差で、蓄積しない |
現在地: **W7.4 は kill 経路でクローズ (バッテリ・shared-on で 22.8 分、f00-f04 が W7 shared 表と一致)。**
12:51:36 開始 (AC powered false / level 79 / 31.0 C / 1 Hz wake watchdog / 画面 Awake)。13:14:26.940 に
com.zte.thermald が停止。温度は skin 54.7 C / cpu0 zone 103.5 C (W7.3 kill ピーク 51.7 / 104.3)。
バッテリでも kill で充電仮説も否定。Box は W6 構成、v53 release APK を復元。W7 系は Vibe の判定待ち。

以前の現在地 (W10/W7.3): **W10 と W7.3 を完了。** W10 は本番 8 frame を 2 run、8 hash が W7 shared 表と一致、速度は記録比
1.083/1.111 倍で同夜ペア 1.29 倍。W7.3 は夜間窓 03:17 に shared-on で走り、f00-f04 の 5 枚一致のあと
03:46:56 に thermald が停止、day/night 仮説は否定された。アプリは W6 構成 `8909068` で確定。
採用判断 (qf32) と受け入れ判断 (W7) は Vibe。

以前の現在地 (W9): **W9 完了 (1.277 倍、1.2 倍線の上)。** f32 乗算が qf32 を返すことによる変換命令が損失の
正体で、qf32 累算で 12 命令に減らして 1.277 倍、画素 bit 一致。詳細は `phase09-gemm/01-pmu-stall.md`。

以前の現在地 (W7): **W7 完了 (順方向の内訳を測定し、共有バッファで 1.23 倍)。** f32 アームの順方向は T=8 で
DSP gemm 約 4.2 s とホスト側約 1.9 s の直列で、2 つのエンジンは重ならない。配置を広げて切替を
333 run から 65 run に減らしても、DSP の elementwise が CPU の 15 分の 1 の速度なので 3.0 倍遅くなる
(負の結果)。activation を HTP の共有メモリに置くとコピーが消え、8 frame のロールアウトが
DiT 62.5 分から 50.7 分 (1.23 倍) になった。画素は f32 アームに対して 130.8 dB、8 bit で 1 段差で
全 8 フレーム一定なので、まだ蓄積していない。残る最大のレバーは DSP の f32 gemm 効率 (ピークの
40-47%) で、次フェーズの仕事。詳細は `phase07-speed/01-forward-time.md`。

以前の現在地 (W6): **W6 完了 (app の 8 frame が W5 f32 と bit 一致)。** 案 A で Box に Oasis 画面を追加し、CLI を
子プロセスとして動かした。APK の `lib/arm64/liboasis_cli.so` は md5 91d6eb61 で strip 無し、skel は
assets から `filesDir` へ展開して `ADSP_LIBRARY_PATH` で渡す。アプリ内の 8 frame x 100 step は W5
タスク D f32 と全 8 ハッシュ一致 (f00 200c66cd / f01 61a20df9 / f02 99ce07f9 / f03 77a155c0 /
f04 fa392a20 / f05 2307dd02 / f06 7c2bdf9a / f07 a42deaa7)、ms/forward は f01 1754.1 -> f07 8878.7
で W5 の 1.03-1.12 倍、DiT 合計 64.0 分。VmSwap 0、MemAvailable 最小 3.53 GB、再起動なし。
途中で 20-25 s/forward まで落ちた原因は、weights を外部 (`/sdcard` = FUSE) に置いていたこと。
page cache から落ちると毎 forward 3.3 GB を FUSE 経由で読み直す。`filesDir` へ 1 回コピーして解消。
CLI の md5 は W5 記録 (2bd276ee) と一致しない: `__FILE__` の path 文字列 119 個を含むため別 worktree
では再現せず、加えて本 phase の 1 コミットが入る。等価性はフレームハッシュで示した。
詳細は `phase06-app/01-box-app.md`。

以前の現在地 (W5): **W5 継続測定完了、採用判定待ち。** 続行指示書の 2 タスクを実測した。タスク E は q8 混成
(全 2-D テンソル Q8_0、617.2 MB、MAC 重み付け rel 5.525e-03) で、本番 100 step x 2 frame の画素は
56.384 dB / SSIM 0.9998 (4 run 同一ハッシュ)、速度は 1242.0-1310.6 ms/forward で q6 と同等
(DSP 399.1 対 426.7 ms)、f32 の 1.5-1.6 倍。タスク D は 8 frame x 100 step を 3 アームで回し、
q6 対 f32 のフレーム毎 PSNR は f01 48.958 dB から f07 36.806 dB へ単調に開き、q8 も 53.014 から
39.487 dB へ同じ傾きで開いた。q6 の 2 run は 8 frame 全ハッシュ一致、8 frame の速度比は 1.85-1.96 倍。
つまり q6 も q8 も 8 frame では横ばいにならず、判定基準 1 (横ばい・worst 45 dB) と 2 (q8 が安定) は
満たさない。残るのは基準 3 (f32 HTP を本番、量子化は短い rollout 用) で、採用判断は Vibe。q6 は
q8 に全長で支配される (同速度で 2 frame +9 dB、8 frame worst +2.7 dB)。8 frame の絶対画素軸は、
device の 100 step 参照が合成プロンプトでベンダーの snippy dump と latent が違うため f00
(138.662 dB) までしか取れず、蓄積は q6 対 f32 で判定した。詳細は `phase05-quant/01-quantized-matmul.md`。

以前の現在地 (W4): **W4 完了 (positive、W3 の結論を訂正)。** W3 は「切替 1 回 21 ms」を DSP カーネル
時間以外の全部と定義したが、その中身は 166 回の HTP dispatch (実測 0.09-0.14 ms、合計 24 ms) ではなく
167 個の CPU セグメントだった。ggml-cpu は `cplan->threadpool` が NULL のとき graph ごとにプールを
作り直す。CLI がプールを渡していなかったため、1 セグメント 17.4 ms、全体で 2.9 s を払っていた。
`GGML_OASIS_CPU_POOL=1` (プロセスで 1 プール) で 3.5 ms/セグメントになり、4 step の A/B/A/B は
CPU 2525 ms/forward に対し HTP 1565 ms (1.61 倍速い)。数値ゲートは 6 run すべて PASS、
フレームハッシュはアーム内で一致。詳細は `phase04-switchcost/01-dispatch-anatomy.md`。
次は本番 100 step の A/B/A/B で同じ判定を取り、次フェーズ (VAE / fps) の判断材料にする。

以前の現在地 (W3): **W3 完了 (negative)。** HTP に matmul を載せる道は数字で否定された。内訳計装
(`GGML_CPU_OP_TIMING`) は CPU バックエンドの本物のノードループで測るので、融合もスレッドプールも
保ったまま。実重み f32 の 1 フレームは matmul 83.5% (8 スレッド) / 90.9% (1 スレッド)、
FLASH_ATTN_EXT は 2.1% / 1.7%。HTP matmul は数値ゲートに PASS (T02 rel 3.3e-06、100 step の画素
124.6 dB で CPU と同等) だが、本番 100 step の A/B/A/B で CPU 3217 ms/forward に対し
HTP 4729 ms (1.47 倍遅い)。rot2 を除いた最良構成でも 4377 ms 対 2128 ms。原因は切替 1 回あたり
約 21 ms の固定費で、1949 ノードの graph では 1 op 単位のオフロードが原理的に合わない。
次に HTP を使うなら、block 単位のオフロードか dispatch のパイプライン化が前提になる。
詳細は `phase03-htp/01-matmul-offload.md`。

## Phase 0: 仕様確定と参照値設計 (PC のみ)

1. safetensors の dump で構成確定: 層数 / hidden / patch / latent / アクション符号化 /
   1 フレームあたりの denoise forward 回数 / dynamic noising の実体 / VAE の op。
2. PyTorch 参照実行 (PC) で参照アーティファクト: 画像 hash、DiT 出力 hash、中間テンソル。
3. op マッピング表: 参照 op -> ggml op -> HTP 対応状況。「ggml に無い op」の列挙。
4. dynamic noising の graph 設計判断。
5. ライセンス確認 (所有者)。

PASS: 参照 hash 2 回一致、op 表完成、graph 設計判断の記録。
やらないこと: 端末を触らない。ggml 実装に着手しない。

## Phase 1: GGUF 化 + ggml graph 実装 (PC)

1. `oasis` を llama.cpp の新アーキテクチャとして登録。convert スクリプトと GGUF 化 (初手 fp16)。
2. DiT graph builder。stable-diffusion.cpp の denoise ループと scheduler を参考にする。
3. ViT VAE graph builder。patch embed は im2col + matmul 相当 (stride = kernel なので reshape + matmul)。
4. PC CPU で参照と比較。fp16 なので bit 一致は要求しない。logits 統計ゲート + PSNR/SSIM の基準を
   ここで記録して凍結する。

PASS: 固定アクション列で生成フレームが視覚一致、logits ゲート PASS、基準の 2 回再現。

## Phase 2: 端末 CPU 動作

1. GGUF とバイナリを導入 (ゲート経由)。LOAD_ONLY -> 数フレーム -> フル rollout の順。
2. 1 フレームあたり所要時間を基準値化 (DiT と VAE を分ける)。
3. メモリ実測: rpcmem / compute buffer / MemAvailable 推移。

PASS: クラッシュなし、参照一致、基準値の記録。

## Phase 3: HTP オフロード (matmul -> attention)

1. env ゲート方式で 1 op ずつ HTP へ。初手は DiT 本体の matmul (F16 経路)。
2. 最初に split timing 計装を入れる (小モデル + 多 op では境界コストが支配し得る)。
3. HVX FA の適用可否は形状で判断する (Phase 0 の結論: batch != 1 のため現行 FA は直接使えない)。
4. 各ステップで hash / 品質ゲート維持 + 冷却後交互 A/B。

PASS: 数値等価ゲート PASS + A/B で改善が有意 (または「効かない」を有意に確定)。
やらないこと: VAE の HTP 化、量子化。

## Phase 4: VAE と残り op

1. VAE デコーダは conv 群ではない (ViT 12 block + patch embed conv 1 個)。内訳を見て判断する。
2. アクション入力と dynamic noising のホスト側実装の最終化 (graph 外で完結するか確認)。

PASS: Phase 3 と同ゲート + VAE 込みの 1 フレーム基準値更新。

## Phase 5: fps 実測と次の一手

1. 初めて fps を測り、内訳を定量報告する。
2. 分岐: split 境界が支配 -> graph 統合 / VAE が支配 -> Vulkan / matmul が支配 -> 量子化 /
   全体が遅い -> forward 回数削減 (蒸留)。
3. QNN 公式経路 (ONNX) の対照測定は 1 回だけ基準値として行う。

## リスクと未確定事項

- ライセンスと入手: HF の条件同意ゲート。取得と商用可否は所有者確認 (コードは MIT)。
- dynamic noising と静的 graph: Phase 0 の結論は「t をテンソル入力にして静的 graph で可能」。
- ggml に無い op: 無し。合成が必要なのは pixel-axial rotary と unpatchify の 2 つ。
- split 境界コスト: 1 ステップ 165 matmul x 99 ステップ = 16335 matmul/フレーム。
  境界コストだけで数秒/フレームになる可能性がある。
- 品質判定: 数値ゲートの基準を Phase 1 で凍結する。
- 熱: run 間 60 秒以上。短時間高負荷なので冷却規則は厳しめ。

## 運用

- 各 Phase の終わりに報告書 (repo 内)、コミット push、Vibe 検証。判定は数値で行う。
- 指示書は Phase 単位で Canvas 化 (差分のみの恒久書式)。本ファイルは地図として維持する。
- 27B / Inkling2 / haruvoice / zenz とのゲート共有は既存どおり。

## 参照

- Oasis 公式: https://oasis-model.github.io/
- 重み: https://huggingface.co/Etched/oasis-500m (条件同意ゲート付き)
- 参照コード (公開ミラー): https://huggingface.co/spaces/tree3po/oasis-game/tree/main/open_oasis_master
- stable-diffusion.cpp: https://github.com/leejet/stable-diffusion.cpp
- Matrix-Game 3.0: https://github.com/SkyworkAI/Matrix-Game
- MoWorld: https://github.com/Moxin-Tech/moworld_base
