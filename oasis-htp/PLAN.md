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
| 5 | 量子化 matmul (32x4 資産) で DSP 56% を削る | `codex/w5-quant` | **本番 A/B 完了、数値ゲートの判定待ち (速度 PASS / 画素 miss)**。mix-q6 は本番 100 step で f32 HTP 1790.9 に対し 1068.8 ms/forward (ペア平均 1.68 倍、クロック中央値補正 1.80 倍)。利得は DSP matmul 1128.1 -> 426.6 ms そのもので、壁の差 700.9 ms が DSP+dispatch 差 710.4 ms と一致。画素は 47.329 dB / SSIM 0.9984 で凍結 60 dB / 0.9995 に届かず (3 run 同値・同一ハッシュ)。閾値据え置きか本番長さでの再凍結かを Vibe 判定待ち |

現在地: **W5 本番 A/B 完了、数値ゲートの判定待ち。** 量子化ゲートは案 1 (mix-q6 + 4 step 実測
由来の表) で凍結され、そのまま本番 100 step の A/B/A/B を回した。結果は速度と数値で割れた。
速度は a1 1938.6 / b1 1237.7 / b2 899.8 / a2 1643.2 ms/forward、ペア平均 1790.9 対 1068.8 で
1.68 倍 (クロック中央値で割ると 1.80 倍、遅いペアでも 1.57 倍)。利得の正体は DSP matmul で、
166 ノード 1 forward あたり 1128.1 -> 426.6 ms (2.64 倍) に落ち、a1-b1 = 700.9 ms が
DSP+dispatch 差 710.4 ms と一致する。CPU 側は split 数 167 とノード集合が両アームで同一で、
残差も 9-33 ms しか動かない。単発 sweep が 1.3 倍としか言わなかったのは、sweep が同じ重みを
8 回繰り返してキャッシュに載せるためで、本番は 1 forward で重み 2.3 GB (q6 で 545 MB) を
1 回ずつ流すのでメモリ律速になる。数値は 4 step の 69.4 dB から 100 step で 47.329 dB まで落ち、
SSIM も 0.9983966 で、凍結した 60 dB / 0.9995 に届かない。b1/b2/c2 の 3 run が同値・同一
フレームハッシュなので形式由来で確定。4 step の数字からゲート案を作ったのは私の設計ミスで、
100 step の denoise が重み誤差を 100 回掛けることを見落としていた。判断待ちの選択肢は 3 つ:
本番長さのゲート (45 dB / SSIM 0.99 + 画像) で受ける、f32 HTP を本番にして量子化は短い
rollout 用に残す、q8 混成を測る (推定 57 dB で 60 dB には届かない)。メモリは重み
2319.1 -> 545.2 MB、実行中 MemAvailable 6.0-6.3 -> 7.7 GB、ロードは再パックで +449 ms。
詳細は `phase05-quant/01-quantized-matmul.md`。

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
