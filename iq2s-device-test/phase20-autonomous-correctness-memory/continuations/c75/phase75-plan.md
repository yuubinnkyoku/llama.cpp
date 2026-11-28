# Phase 75 計画メモ: ID カーネルの IQ1/IQ2 対応（真の部分D）

## 目的

GSQ Q2_K_XL の gate/up（IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS）を HTP の MUL_MAT_ID で実行できるようにし、CPU セグメントを削減して decode を高速化する。現在の decode は 213〜216 ms/step（8 threads）で、gate/up の CPU 実行が上限要因。

## 現状のコード位置

- host: `ggml_hexagon_supported_mul_mat_id` の対応型は Q4_0/Q4_1/Q8_0/IQ4_NL/MXFP4/Q4_K/Q5_K/Q6_K/Q3_K/Q2_K の 10 種。IQ1/IQ2/IQ3 は非対応 → CPU。
- DSP: `hvx_mm_init_vec_dot` の tiled カーネルは上記 10 種分。**IQ2_XS/XXS は「MUL_MAT_ID 非対応のため tracing 名のみ」**（コメントあり）。IQ1_S/IQ1_M/IQ3_XXS は名前のみ。
- 非 ID の repacked 経路には `hvx_mv_2d_repacked_iq2f`（IQ2_XS/XXS）と iq3_xxs/iq3_s のカーネルが既にある。**ID 用の tiled_vec_dot に流用できる可能性が高い**。

## 実装手順（案）

1. **IQ2_XS/XXS（最優先）**: 非 ID の iq2f カーネル（tile レイアウト + LUT）を `tiled_vec_dot_iq2f_32x1` として ID 経路に接続。`hvx_mm_init_vec_dot` に IQ2 の vec_dot を設定。host の対応型に IQ2_XS/XXS を追加。
2. **IQ2_S**: 既に tiled_vec_dot_iq2_s_32x1 があるので、host 型リストへの追加と ID 経路の検証のみ。
3. **IQ1_S/IQ1_M**: IQ1 の LUT と tile レイアウトが必要（非 ID に iq1 カーネルがあるか要確認）。IQ3_XXS も同様。
4. 各段階で: 同一セッション A/B（decode 32-step、8 threads、warmup + 60 秒間隔）、品質ゲート（64-step）、hash 再凍結（GSQ の新 hash）。
5. rpcmem: up-12 で HTP 5.49 GB（曲線取得済み）。up-6/12 の範囲で段階的に。

## 注意

- 前回の「バッファのみ HTP」（up-6 の override）は decode を悪化させた（213→258〜353）。**op を HTP で実行できるカーネル対応が必須**。
- メモリは 11 GiB 窓が取りにくい。測定は冷却 + 交互 A/B で。
- カーネル追加は配置が変わり logits が変わるため、採用時は hash 再凍結（Phase 65 手順）。
