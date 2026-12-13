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
| 3 | HTP オフロード (matmul -> attention) | `codex/w3-htp` | 進行中。op 内訳の計装と HTP matmul ゲートは実装・ホスト検証済み。端末測定は 12/13 14:50 からの端末オフラインで阻塞 |
| 4 | VAE と残り op | `codex/w4-vae` | 未着手 |
| 5 | fps 実測と次の一手 | `codex/w5-measure` | 未着手 |

現在地: **W2 完了 (W2a + W2b)。実重みで端末が 100 step x 2 frame を完走し、書き出したフレームは
ホスト参照と PSNR 124.4 dB (max_abs 3.4e-05)、2 run はビット一致。本番設定の 1 frame は
DiT 100 本 x 3.45 s + VAE 3.1 s = 348 s (DiT 99.1%)。クロックは 5.9 分間の連続負荷で
1.67〜1.79 GHz を維持し、W2a の「8 秒で床」は状態依存と判明 (報告書 `## Clock state` に訂正)。
ゲートは実重みで再凍結 (f32 3e-4 / f16 2e-2 + rms 5e-3 / 画素は据え置き)。**
詳細は `phase02-device/01-cpu-rollout.md`、証拠は `phase02-device/artifacts/`。
次は W3 (HTP オフロード)。開始時の基準は上記 348 s/frame。Phase 1 の証拠は
`phase01-ggml/artifacts/`、参照 harness は `tools/reference_run.py`。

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
