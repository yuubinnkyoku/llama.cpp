# W1 follow-up: HTP 64-token collapse mitigation probes

- 実施: 2026-12-20 (DSH)
- 基準: `0e02c5525` (W1 report), branch `codex/llada-w0-arch`
- 端末: NX741J, `NPU_ADB_SERIAL=192.168.55.12:5555`
- Gate: すべて `--project llada --min-mem 7`。失敗 run はない。

## まとめ

W1 で見えた「HTP math64 が steps/block 8 で崩壊する」残差を、同一 model/同一 prompt の
steps/block 増加と partial offload で追試した。

- HTP math64 の崩壊は repeat でも同一 hash。再現性がある。
- **steps/block 24 (total steps 72) で math64 は read できる文章になった**。steps/block 16 ではまだ `the` の反復が残る。
- **steps/block 32 (total steps 96) で math64, chat64 とも natural に読める**。
  math は 8 から 24 の間で改善、chat は 24 では語の破損が残り 32 で解消した。
- `-ngl 32` の partial offload は math64 の崩壊を消したが、chat64 は崩れ、速度は ngl33 の約 3 倍遅い。
  `offloaded 32/33` で CPU fallback が入るため、単純な speed 改善策にはならない。

有効な追試はすべて rc 0、gate status の project assert に合格し、`peak_swap_kb=0`（ただし
ngl32 の verbose run だけ 1,280 kB）。W1 の本体の A/B/A 数値は変更しない。

## 1. steps/block sweep

条件は math/chat の 64 new token、ub 96、block length 32、ngl 33、same prompt 32。
`steps/block` は `--diffusion-steps` を `steps/block = steps / (ub/block) = steps / 3` で換算。
実 forward は `steps/block * 2 + 1`（最終 block の empty step 1 decode を含む）。

| prompt | steps/block | --diffusion-steps | 内部 total ms | wall ms | 実際の forward 数 | 生成 hash |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| math | 8 (repeat) | 24 | 2,735.13 | 9,220 | 17 | `a209b606...` (original と同一) |
| math | 16 | 48 | 5,405.24 | 14,350 | 33 | `654f6afd...` |
| math | 24 | 72 | 8,442.31 | 16,440 | 49 | `aa19e7f1...` |
| math | 32 | 96 | 10,942.56 | 17,410 | 65 | `c66ae844...` |
| chat | 8 (repeat) | 24 | 2,818.26 | 11,260 | 17 | `4adf8b8f...` (original と同一) |
| chat | 16 | 48 | 5,343.99 | 12,250 | 33 | `e73bb9b3...` |
| chat | 24 | 72 | 7,968.39 | 16,430 | 49 | `d36dc956...` |
| chat | 32 | 96 | 10,789.82 | 19,490 | 65 | `7f4eabfb...` |

判定は実際の出力文で行った。

- math / steps 8, repeat: `<think> Got it... 17 plus 25 is 42. So,, to answer the,, the,,, the,,, the, ...` の反復。
- math / steps 16: `the answer should be 42. The, the, the, ...` とまだ崩壊。
- math / steps 24: `The question is asking for 17 plus 25. I need to add those two numbers together. Let me do the math. 17 plus 25. Let's add the ones place first: 7 plus 5 is 12` で反復なし。
- chat / steps 8, repeat: `... one short sentence,isely ... Maybe'sHello! ... Let, no, Let'sHello` の崩れ。
- chat / steps 16: `Maybe'say there' first ...` の語の破損は残る。
- chat / steps 24: `Maybe'say there' first, no, wait ...` の破損は残る。
- chat / steps 32: `Let me think of a friendly, short greeting. Maybe something like "Hi there! How are you today?" ...` で自然。

steps/block 32 は steps16 の HTP と比べて内部時間が math 10,942.56 / 5,405.24 = 2.02 倍、
chat 10,789.82 / 5,343.99 = 2.02 倍。W1 の steps/block 8 と比べると約 3.8 倍。
W1 の 1 応答 wall 10.26 秒に対して、この追試の read 可能条件は math 17.41 秒 / chat 19.49 秒だった。

## 2. partial offload: `-ngl 32`

steps/block 8 のまま `-ngl 32` にした math/chat 64-token 追試。

| prompt | total ms | wall ms | 生成 hash | 出力 |
| --- | ---: | ---: | --- | --- |
| math | 8,496.48 | 16,570 | `5803b6e6...` | 崩壊なし (`Let17 + 25 is 42. So the answer should be 42.`) |
| chat | 8,433.23 | 16,520 | `1faa1383...` | 語の崩れが残る (`Let, let's "Hi! How to...`) |

verbose の `-ngl32` run:

```text
load_tensors: offloading output layer to GPU
load_tensors: offloading 31 repeating layers to GPU
load_tensors: offloaded 32/33 layers to GPU
sched_reserve: graph (pp bs=96, tg bs=1): nodes = 937 / 937, splits = 5 / 7 ...
## SPLIT #0: HTP0
## SPLIT #1: CPU
## SPLIT #2: HTP0
...
```

`-ngl33` の `splits=1`, CPU assigned node 0 に対し、`-ngl32` では **CPU fallback が入る**
（offloaded 32/33、layer0 の node が CPU）。1 forward は ngl33 の約 160-170 ms から
約 500 ms へ上がった。verbose run の peak swap は 1,280 kB で 1 GiB 未満。
ノード割り当ての集計は [w1-followup-splits-nodecheck.txt](evidence/w1-followup-splits-nodecheck.txt)。

この partial offload は math の崩壊には効いたが chat には効かず、steps sweep より遅い。
W2 の第一候補は steps/block 32 とし、ngl32 は補助的な切り分け材料に留める。

## 3. 再現手順と証拠

使用 runner は W1 と同じ `run-probe-device.sh`、script は:

- [18-followup-sanity16.sh](scripts/18-followup-sanity16.sh): s8 repeat, s16 math/chat
- [19-followup-sanity32.sh](scripts/19-followup-sanity32.sh): s32 math/chat
- [20-followup-sanity24.sh](scripts/20-followup-sanity24.sh): s24 math/chat
- [21-followup-ngl32.sh](scripts/21-followup-ngl32.sh): ngl32 math/chat
- [22-followup-ngl32-splits.sh](scripts/22-followup-ngl32-splits.sh): ngl32 verbose split dump

結果 JSON/log/metrics は [evidence/results/](evidence/results/) の `followup_*`。
host gate logs は [w1-gate-followup.log](evidence/w1-gate-followup.log),
[w1-gate-followup32.log](evidence/w1-gate-followup32.log),
[w1-gate-followup24.log](evidence/w1-gate-followup24.log),
[w1-gate-followup-ngl32.log](evidence/w1-gate-followup-ngl32.log),
[w1-gate-followup-ngl32-splits.log](evidence/w1-gate-followup-ngl32-splits.log)。

詳細数値は [w1-followup-summary.json](evidence/w1-followup-summary.json) と各 `*.metrics.txt`。
W1 の元の [03-terminal-ab.md](03-terminal-ab.md) と 01/02 host 報告書は触っていない。

## 4. 限界

- s24/s32 の改善は各条件 1 run。s8 repeat の hash 同一性は確認したが、s24/s32 の
  seed や prompt を変えた再現性は未取得。
- サンプルは 64 token の 1 prompt ずつであり、full length の品質ゲートではない。
- ngl32 の CPU fallback は `sched_reserve` と verbose node dump からの読み。
  CPU node 数は 375 / 16344 (debug の node assignment) で、32/33 層のうち 1 層が CPU。
- `steps/block 32` は W1 の A/B/A 条件ではない。W1 の速度値 (174 ms/forward, 1.566 s)
  は steps/block 8 のもの。W2 の条件選定は quality-gate と一緒に決める必要がある。
- この追試では code は追加していない。コード変更は生じていない。
