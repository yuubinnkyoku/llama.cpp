# Phase 83（Upstream Lane）: 27B 実機 A/B/A（継承タスクの再開）

作業日: 2026-12-13 13:45-14:05。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c82`（branch `codex/c83-27b`）。
Phase 82 で「モデル不在」として未実施だった継承タスク（27B 実機 A/B/A、splits、TOKEN id）を実施した。

## 0. 結論

- 標準モデルは**端末に存在した**。`/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf`、9,259,510,912 B、sha256 `16c98021...4135ecb`（期待値一致）。Phase 81/82 の走査がこのパスを拾えていなかった。
- **A/B/A 完了**。splits は A1 73 / B 262 / A2 73 で、**lib セットに従う**。Phase 79 の A/B/A（246/262/246）と同じ性質。
- **TOKEN id は 4 run すべて `3404 / 3655 / 364 / 11`**。CPU 参照（ngl 0、splits 1）と一致し、Phase 79 の値とも一致。
- **クラッシュ 0 件**。`dspqueue` 異常なし、`guard stopped=0 read_error=0` が 4 run すべて。
- 27B のモデルは 12 種の量子化型が混在し、64 層中 44 層で `ffn_gate` と `ffn_up` の型が違う。ただし **IQ2_S+IQ3_S の同一 src1 ペアは存在しない**ため、Phase 82 が直した偽陽性融合はこのモデルでは踏まれない（§3）。

## 1. モデルの同一性

```
/data/local/tmp/llama.cpp/models/Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf
9259510912 bytes  mtime 2026-09-30 22:14:22 +0900
16c9802111aa9ef3acde465188d6d601f8db128ee3d828ad983a5caca4135ecb
```

期待値 `16c98021` / 9,259,510,912 B と一致。mtime が 9 月末なので、Phase 81/82 の時点でも同じ場所にあった可能性が高い（探索側の不備）。端末の既存スクリプト（`p56_cli.sh`、`p64_tiled.sh` 等）も同じパスを参照している。

## 2. ビルド

§9.1 レシピ（SDK CMake 3.28.3、NDK 29、`-DPREBUILT_LIB_DIR=toolv19_v81`、`armv8.6-a+dotprod+i8mm`、`GGML_OPENMP=OFF`）で 2 セット。

| set | 元 | build dir | base | cpu | hexagon | skel |
| --- | --- | --- | --- | --- | --- | --- |
| up83a (A) | `e79ceba83`（6 コミット、融合修正込み） | `llama.cpp-c82/build/c82` | 0d5c9d44 | 78fa7547 | adc482ce | 3837f2f5 |
| up83b (B) | `a9d9b7e28`（素の上流） | `llama.cpp-b82/build/b82` | 88c51475 | 3c5fdcc9 | 7b62404a | 43aedf0d |

- A は Phase 82 のビルドをそのまま使った（コードは `e79ceba83` と同一、以降の差分は docs のみ）。
- B は本フェーズで新規ビルド（`BUILD_EXIT=0`、13:45 開始 13:51 完了）。
- 端末の stock 4 lib は d950aa96 / abecaf60 / c9dadbde / cdc628a9 で、**4 run すべての前後で不変**。evid スクリプトは開始時に stock のハッシュを検査し（不一致なら `P83E REFUSING` で中止）、終了時に snapshot から戻して `P83E_RESTORED` で再検査する。今回は 4 run とも開始検査と復元検査を通った。Phase 82 で確認できなかった目標 0 の実機側は、これで充足した。
- A と B の差は Phase 82 の 6 コミットのみ（B は上流そのもの）。CPU lib も別物なので、B は「PR 無しの基準」として扱う。

## 3. 27B モデルの型構成（融合の当たり判定）

GGUF ヘッダ（先頭 12 MB を `adb exec-out` で取得）を解析した。

| 型 | テンソル数 |
| --- | --- |
| F32 | 353 |
| BF16 | 96 |
| IQ3_XXS | 82 |
| IQ3_S | 64 |
| IQ2_S | 62 |
| IQ2_XXS | 59 |
| IQ2_XS | 46 |
| Q2_K | 41 |
| IQ1_M | 18 |
| IQ4_XS | 14 |
| Q4_K | 9 |
| IQ1_S | 7 |

合計 851 テンソル。PR の 4 型がすべて入っている。

`ffn_gate` と `ffn_up` は同じ活性化を共有するので、#33861 の融合（MUL_MAT_NX）の候補になる。64 層の内訳:

- 同型 20 層、異型 44 層。
- 旧比較（2048 丸め）で融合できた同バケット異型ペアは **9 層**: blk.3 / 18 / 20 / 21 / 30（IQ2_XS+IQ2_XXS）、blk.25 / 26 / 61（IQ2_XS+IQ3_XXS）、blk.41（IQ2_XXS+IQ3_XXS）。
- **IQ2_S+IQ3_S のペアは 0 層**。IQ3_S は IQ3_XXS または Q4_K と、IQ2_S は IQ2_XXS / IQ2_XS / Q2_K と組になっている。
- したがって Phase 81 が見つけた偽陽性融合（IQ2_S+IQ3_S）は、このモデルでは**踏まれない**。27B のクラッシュは「このモデルでは起きない」だけで、型の組合せ次第では起きる。

## 4. A/B/A 実測

端末 `/data/local/tmp/c46-27b`、`p83_evid.sh`（c79 の `p79_evid.sh` と同型、lib 差し替え・復元証明つき）で 1 run ずつ。
モデルは ngl 44、prompt 128 tokens、4 forwards、`P53_PROMPT_TOKENS=128`。

| 順 | set | ngl | splits | TOKEN id | prefill ms | decode ms | wall s | swap pages | mem0 kB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | up83a | 44 | **73** | 3404/3655/364/11 | 60,967 | 1,076 | 90 | 533,107 | 10,700,984 |
| B | up83b | 44 | **262** | 3404/3655/364/11 | 89,665 | 2,520 | 120 | 241,922 | 11,139,352 |
| A2 | up83a | 44 | **73** | 3404/3655/364/11 | 52,745 | 1,798 | 85 | 268,734 | 11,328,508 |
| CPU | up83a | 0 | **1** | 3404/3655/364/11 | 86,458 | 1,097 | 109 | 260,608 | 8,047,732 |

- `graph: nodes = 3848` は 4 run とも同じ。差は分割数だけ。
- A1 と A2 の logits は完全一致（22.1642494 / 22.5535622 / 25.1203098 / 24.9531555）。**決定的**。
- CPU 参照の logits は 22.1513119 / 22.5931625 / 25.1360302 / 25.0044041 で、A とは 1e-2 台の差。id は一致する（Phase 79 と同じ傾向）。
- B の logits は A と別値（22.215086 / 22.5135021 / 25.1281128 / 24.8618832）。tiled 型が載らない別カーネルなので当然。id は一致。
- **splits は lib セットに従う**（A1 73 -> B 262 -> A2 73）。Phase 76/79 の結論と整合。A の 73 は Phase 79 の「4 型有効」の 73 と同値で、**rebase 前の分割に戻っている**（#33861 の混合融合はこのモデルでは使われないため）。
- 速度は比較に使わない。A1 と A2 で prefill が 60.9 s と 52.7 s（15% 差）。Phase 76 と同じく run 間変動が大きい。
- 異常終了 0 件。`guard stopped=0 read_error=0` が 4 run すべて。logcat に adsprpc / fastrpc / subsys の異常なし（4 run とも 0 行）。

### 4.1 ゲート記録

2 セッションに分かれた（B のビルド完了を待つ間に A を流したため）。A/B/A の A1 と B の間にセッション境界がある。

- session 1: 13:49:58 取得 -> 13:53:50 解放（pid 2875）。CPU 参照 + A1。
- session 2: 13:55:43 取得 -> 13:59:36 解放（pid 3790）。B + A2。
- どちらも `--project 27b`、`GATE_LOST` (74) なし、`SESSION_EXIT=0`。
- モデル確認とデバイス調査で 13:46-13:47 に短い取得が 4 回（すべて即解放）。

```
== NPU gate status 2026-12-13 14:01:46 ==
lock:   free
token:  (none)
mem:    MemAvailable=9 GB (9866992 kB)
```

## 5. 判定

| 項目 | 期待 | 実測 | 判定 |
| --- | --- | --- | --- |
| モデル同一性 | `16c98021` / 9,259,510,912 B | 一致 | PASS |
| A の完走 | rc 0 | rc 0、exit 0 | PASS |
| TOKEN id | 3404/3655/364/11 | 4 run すべて一致 | PASS |
| A/B/A の splits | A が B より少なく、A1 = A2 | 73 / 262 / 73 | PASS |
| クラッシュ | 0 | 0（guard 0/0、logcat 異常なし） | PASS |
| stock 4 lib | 不変 | 4 run 前後で不変 | PASS |

PR（`hexagon-iq-tiled` 6 コミット）は 27B を 128 token prefill + 4 step で完走し、CPU 参照と同じ id を出し、splits も Phase 79 と同値。**27B 載せ替えで壊れる兆候は無い。**

## 6. やっていないこと / 確定していないこと

- **融合修正の「前」との 27B 比較はしていない**。5 コミット版（`5ef96e3ec`）をビルドして同一条件で回せば、修正が 27B の splits / id を変えるかを直接言える。本フェーズはモデル型の census（§3）から「IQ2_S+IQ3_S ペアが無いので踏まれない」と判断して省略した。**推測であって実測ではない。**
- 27B の graph 上で実際に `MUL_MAT_NX` が何個作られたかは数えていない。`nodes = 3848` と splits だけを見ている。
- prefill / decode の速度比較はしていない（指示どおり。run 間変動が大きい）。
- `decode-probe` の 4 step だけ。長い生成、split 指示、TOKEN id 以外の品質指標は見ていない。
- iq3_s の 1 要素差（Phase 81 から継承）は未解決のまま。本フェーズは触っていない。
- 27B 以外のモデル（Inkling 2、Qwen4 等）は回していない。

## 7. 資産

- `p83_evid.sh`: 端末側。lib 差し替え、stock 復元、P83E_* 出力（c79 版の relay、接頭辞のみ変更）。
- `p83_run.sh`: host 側。set の push、evid 起動、log の pull。
- `p83_push.sh`: set の push と sha256.txt 作成。
- `logs/`: run ごとの evid log と、端末から pull した stderr/stdout/exit（`.gitignore` 対象）。
