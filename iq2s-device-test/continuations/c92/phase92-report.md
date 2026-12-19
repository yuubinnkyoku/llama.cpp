# Phase 92: HMX w8a8 n=1 実験 (tbo A/B -> 判定)

作業日: 2026-12-19 13:38-14:20 (JST)。作業場所: `D:/ghq/github.com/yuubinnkyoku/llama.cpp-c88`。
ブランチ: `codex/c92-tq10-w8a8-n1` (base = `codex/c90-tq10-hmx-w8a8` tip `37ff58bc0`。c91 の使い捨て計装は持ち込んでいない)。

## 0. 判定

| 項目 | 結果 |
| --- | --- |
| 目標0 コード読解 | DONE (§1) |
| 目標1 実装 (`GGML_HEXAGON_MM_W8A8_N1=1`, 既定 off) | DONE (§2) |
| 目標2 数値ゲート | **PASS** — tbo test 41/41 (env off / on とも), Loyal 短 run の TOKEN 列は off と完全一致 (§3) |
| 目標3 tbo perf A/B | **NO-GO** — n=1 は 6 形状すべてで w8a8-pad が HVX の **約 2.0-2.1 倍遅い** (on/off 1.97-2.12) (§4) |
| 目標4 end-to-end | **実施せず** (GO 時のみの指示。NO-GO のため) |
| 目標5 報告書 | 本報告書 |

**判定: NO-GO。** 判定基準「w8a8-pad n=1 が HVX n=1 の 1.2 倍以上 -> GO、1.0 倍未満 -> NO-GO」に対して、
全 6 形状で on/off = 1.97-2.12 (>1 は遅い)。**このレバー (n=1 を w8a8 に載せる) はクローズ。**

理由 (実測と整合): w8a8 の HMX は m を 64 行単位に pad する (`m_align = 64`, §1.1)。
n=1 でも 64 行タイルのコストがかかり、n=4/n=8 の on と同じ USEC になる (4096x14336: n=1 445 us, n=4 450 us, n=8 444 us)。
HVX の n=1 (223.8 us) の 2 倍の仕事をすることになる。**4 行 pad では済まない** (最小粒状はハードの 32x32 タイル、w8a8 solver は 64)。

## 1. 目標0: コード読解

### 1.1 `HTP_MM_HMX_MIN_NROWS = 4` の由来

- 定義: `ggml/src/ggml-hexagon/htp/matmul-ops.h:21` `#define HTP_MM_HMX_MIN_NROWS 4`
- 使用: `htp-kparams.cpp:765` の `htp_matmul_is_hmx_eligible` の `if (m <= HTP_MM_HMX_MIN_NROWS) return false;` が唯一の eligibility 判定。
  あと 3 箇所は prefetch ヒューリスティック (`max_prefetch = (nrows > 4) ? 2 : 16`; htp-kparams.cpp:1045, 1073, 1513) のみ。
- 由来: 最初の導入は commit `8be759e6f` (2026-06)。そのときのコメントが **"M alignment: Use HMX when M > HTP_MM_HMX_MIN_NROWS"**。
  **ハードの定数ではなく、ソフトの閾値** (commit message にも hardware 制約の記述なし)。
- HMX の m 粒度 (ハード): docs/backend/snapdragon/developer.md "HMX hardware operates strictly on 32x32 FP16 tiles"
  (`HTP_TENSOR_TILE_N_ROWS = 32`)。w8a8 の solver は **m_align = 64** (`htp/matmul-ops.h:1193`, `m_align = is_w8a8 ? 64u : HTP_MM_HMX_TILE_N_ROWS`)
  なので、w8a8 では m は 64 行に切り上がる。pipeline は m > 32 (`htp_mm_hmx_pipeline`) なので n=1 は sequential 経路。
- つまり 4 は「n<=4 は padding 損で HMX が HVX より遅い」というソフトの損益分岐。今日の実測 (n=1 で 2x 遅い) はこの閾値の選定と整合。

### 1.2 pad の設計 — 明示的な pad テンソルは不要

- eligibility の m チェックを env で開けるだけで、既存の `htp_kparams_solve_hmx_mm` が
  `m_target = align_up(ne11_padded, 64)` で 64 行タイルを確保し、カーネルは **実 m 行だけループ**して出力する:
  - `hmx_w8a8_mm_2d`: `for (mr = 0; mr < m; mr += m_chunk_n_rows) { n_rows = min(m-mr, m_chunk_n_rows); ... out_p.n_rows = n_rows; }`
  - 出力 store は `hmx_w8a8_transfer_output` に `n_rows` を渡す -> 有効行 (row 0) のみ書く。
  - タイル内の pad 行は VTCM のタイルバッファ内で完結し、グローバル出力テンソルの範囲外には書かない。
  - `n_row_tiles = ceil_div(n_rows, 64)` (n=1 -> 1 tile)。
- 「4 行 pad」は行わない。pad は solver の m_target=64 のみ。n=1 の実タイルは 64 行分のコスト。
- 出力バッファのオーバーラン: tbo test は MODE_TEST で sentinel を自動付加 (両隣のガード) する。
  env on の 41/41 PASS は sentinel 検査も PASS したという意味 (§3)。

### 1.3 rescale の実行タイミングとメモリ

- `hmx_w8a8_rescale_weight_chunk(...)` は **カーネル実行の中** (hmx_w8a8_mm_2d:681 ほか、mm/nx/id 各経路) で **毎回** 呼ばれる。repack 時の 1 回ではない。
  ただし `rescale_p.vtcm_weight_buf = rt->vtcm_scratch[0]` で、**書込み先は VTCM (scratch)**。
  グローバルに w8a8 用の重みを別途持つわけではない -> **メモリ増は無し** (HVX 用の tiled 重み 5.84 GiB だけが残る)。
  代わりに毎回の計算で rescale のコストがかかる (n=1 では n>=5 と同じ 64 行分の重み rescale も毎回)。
- 参考: n=8 w8a8 は Phase 90 で 2.08 TFLOPS (HVX 比 2.36x) だった。n=1 でも同じ 64 行タイルのコストを払う。

### 1.4 NX (MUL_MAT_NX) の n の扱い

- `htp_kparams_solve_mmnx` (htp-kparams.cpp:1456) も `htp_matmul_is_hmx_eligible` を呼ぶ (同:1491 付近)。
  同じ m チェックを共有する -> **`GGML_HEXAGON_MM_W8A8_N1=1` 1 つで MUL_MAT / MUL_MAT_NX / MUL_MAT_NX_GLU の全部が切り替わる**。
- NX の w8a8 経路 (hmx_w8a8_mm_nx_2d 等) は Phase 90 で n=512 の実績あり。n=1 の w8a8 NX も
  同じ m 粒度の問題を払う (本 Phase の tbo は通常 MUL_MAT 形状で判定。NX 固有の追加検証はしない)。

## 2. 実装

4 ファイルの変更 (c92 ブランチのみ、env 既定 off)。

| file | 変更 |
| --- | --- |
| `ggml/src/ggml-hexagon/ggml-hexagon.cpp` | `int opt_mm_w8a8_n1 = 0;` + `getenv("GGML_HEXAGON_MM_W8A8_N1")` の parse |
| `ggml/src/ggml-hexagon/htp-common.h` | `extern int opt_mm_w8a8_n1;` |
| `ggml/src/ggml-hexagon/htp-kparams.cpp` | eligibility の m<=MIN_NROWS 判定を env で開ける (TQ1_0 のみ) |
| `tests/test-backend-ops.cpp` | perf ケースに Loyal decode 形状を追加 (検証用) |

```c
    const int m = is_matmul_id ? ne12 : ne11;
    if (m <= HTP_MM_HMX_MIN_NROWS) {
        // Phase 92: opt-in small-m w8a8 for TQ1_0; the solver pads m to the 64-row w8a8 tile
        if (!opt_mm_w8a8_n1 || wtype != GGML_TYPE_TQ1_0) {
            return false;
        }
    }
```

- env 名: **`GGML_HEXAGON_MM_W8A8_N1`** (0/1, 既定 0)。1 で **TQ1_0 のみ** m<=4 が HMX 候補になる
  (他 weight type は従来どおり m<=4 は HVX)。
- w8a8 の選択は従来どおり `htp_kparams_solve_hmx_mm` の中 (`opt_mm_select >= 3` 等)。TQ1_0 は w8a8 weight type なので w8a8 kernel が選ばれる。
- `tests/test-backend-ops.cpp` の perf ケース追加 (Loyal 形状、bs=1/4/8):
  `{17408,5120}, {5120,17408}, {10240,5120}, {6144,5120}, {5120,6144}` x bs `{1,4,8}` の 15 件 (TQ1_0 x F32)。
  既存の 4096x14336 x bs{1,2,3,4,5,8,512} はそのまま。

## 3. 目標2: 数値ゲート

### 3.1 tbo test (41/41, env off / on とも)

| run | env | 結果 | cap0max start->end | tz0 start->end |
| --- | --- | --- | --- | --- |
| t92_off | `GGML_HEXAGON_MM_W8A8_N1=0` | **41/41 tests passed**, 2/2 backends passed | 3.19 -> 3.19 GHz | 34.2 -> 36.5 C |
| t92_on | `GGML_HEXAGON_MM_W8A8_N1=1` | **41/41 tests passed**, 2/2 backends passed | 3.63 -> 3.63 GHz | 31.9 -> 33.0 C |

- コマンド: `test-backend-ops test -o MUL_MAT -b HTP0 -p 'type_a=tq1_0,'`
- **env on では n<=4 のケース (例 m=16 n=1 k=256) が w8a8 padded 経路に落ち、CPU 参照と一致**。
- MODE_TEST は sentinel テンソルを付けて前後バッファの破壊を検出する (test-backend-ops の add_sentinel)。
  PASS は **出力バッファ/隣接メモリの破壊なし** を含意する。
- env off は従来どおり 41/41 (回帰なし)。

### 3.2 Loyal 短 run (llama-completion, -n 24, temp 0, seed 42, ngl 65)

| run | env | eval ms/token | tokens | 出力 |
| --- | --- | ---: | --- | --- |
| s_off | 0 | 159.86 | 23 | (A) |
| s_on | 1 | 366.27 | 23 | (A) 完全一致 (cli.out 140 B 同一) |

- `llama-completion -m ... -ngl 65 -c 512 -n 24 -no-cnv -s 42 --temp 0 -p "The quick brown fox jumps over the lazy dog."`
- **greedy の 23 TOKEN 列が off と on で完全一致** (cli.out 140 bytes same)。クラッシュ 0、rc=0。
- 短 run でも on は 2.29 倍遅い (366 vs 160 ms/token)。
- errors=1 は既知の `common_fit_params: failed to fit ... n_gpu_layers already set by user to 65, abort` の W 警告 (無害)。

## 4. 目標3: tbo perf A/B (判定の本体)

ngl 65 の decode で支配的な形状 (Phase 91 p1 の profile usec 上位) + Phase 90 標準形状。
各形状 3 ラウンド、同一ラウンド内で off/on を交互 (A/B/A/B...)。各 run で cap/tz を記録。

_表の値は 3 run の median (us/run)。off = HVX (env 0)、on = w8a8 pad (env 1)。_

| shape (m x n x k) | off (us) | on (us) | on/off | 判定 |
| --- | ---: | ---: | ---: | --- |
| 4096 x 1 x 14336 (Phase90標準) | 223.80 | 444.96 | 1.99 | NO-GO |
| 17408 x 1 x 5120 (MUL_MAT_NX, 16.7%) | 327.16 | 680.94 | 2.08 | NO-GO |
| 5120 x 1 x 17408 (MUL_MAT+ADD, 8.6%) | 338.35 | 665.86 | 1.97 | NO-GO |
| 10240 x 1 x 5120 (MUL_MAT_NX, 6.0%) | 194.08 | 412.09 | 2.12 | NO-GO |
| 6144 x 1 x 5120 (3.0%) | 116.15 | 244.63 | 2.11 | NO-GO |
| 5120 x 1 x 6144 (3.0%) | 120.50 | 243.16 | 2.02 | NO-GO |

**n=1: 全 6 形状で on は off の 2.0 倍前後遅い (on/off 1.97-2.12)。GO の 1.2 倍に届かない -> NO-GO。**

### 4.1 n=4 / n=8 の参考 (pad コストの検証)

| shape | off (us) | on (us) | on/off | 備考 |
| --- | ---: | ---: | ---: | --- |
| 4096 x 4 x 14336 | 566.63 | 449.52 | 0.79 | on が 1.26 倍速い |
| 4096 x 8 x 14336 | 461.52 | 443.63 | 0.96 | on が 1.04 倍速い |
| 17408 x 4 x 5120 | 868.44 | 675.20 | 0.78 | on が 1.29 倍速い |
| 17408 x 8 x 5120 | 676.91 | 686.64 | 1.01 | 同等 |

- **n=1/4/8 の on がほぼ同じ時間** (4096x14336: 444.96 / 449.52 / 443.63 us) -> 64 行タイル固定コスト。
  「n=1 を pad しても n=8 が得る 2 倍高速化は出ない」ことの直接証拠。
- 副次: **n=4 (m<=4 の境界) は env on で 1.26-1.29 倍速くなる** (HVX より w8a8 が有利)。
  decode (n=1) には無関係だが、4 トークンの verify バッチ等では小さい利得がある。閾値を 4 から 4 のまま (m<4 で w8a8 を選ぶと遅い) にする限界として記録。
- 各 shape の生 3 run: off [223.8, 218.2, 225.9] / on [445.0, 439.8, 450.8] (4096x1x14336) など。
  全生値は `logs/ab_*.log` (60 logs)。

### 4.2 条件

- tbo perf は DSP 律速のため cap 依存は小さい (Phase 91)。それでも各 run の cap0max/cap6max/tz0 は記録済み。
  A/B 中に cap0max は 0.88〜3.63 GHz と変動した (start->end 同一が 40/60)。
  隣接 A/B ペアは同じ時刻の連続なので条件は近い。比はどのペアでもほぼ一定 (1.97-2.12) で、cap 差の影響は見えない。
- コマンド: `test-backend-ops perf -o MUL_MAT -b HTP0 -p 'type_a=tq1_0,type_b=f32,<shape>,'`。
  filter の `type_b=f32` は tbo の type_b 指定。追加した 15 件の perf ケースで shape を選べるようにした (§2)。

## 5. GO/NO-GO 判定と所見

- **NO-GO**。判定基準の「1.0 倍未満 -> NO-GO」に該当 (on/off = 1.97-2.12 で、その逆数の 0.47-0.51 倍)。
- 原因: w8a8 HMX の m タイルは 32 行 (ハード粒度) を 2 つ並べた 64 行、`m_align=64`。n=1 でも 64 行分の仕事。
  HVX n=1 (529.7 GFLOPS) の方が安い。**4 行 pad は不可能** (32x32 タイル未満の粒度がない)。
- **このレバー (n=1 を w8a8 に載せる) はクローズ** (指示どおり)。Phase 92 指示書の目標4 (end-to-end) は GO 時のみなので未実施。
- Phase 91 の見積り (X=2 で 84 ms) は「matmul が 2 倍速くなる」仮定だったが、実測は X<1 (0.5 倍) -> その外挿は不成立。
- 「env on を既定にするか」: **所見として、n=1 decode では推奨しない** (2 倍遅い)。n=4 での 1.26-1.29 倍の利得はあるが、
  env を既定 on にすると n=1 が遅くなるので、n=4 専用の別ゲートにするなら別途実装/検証が必要。所有者判断。
- Phase 91 の T_wall 139.1 ms の内訳 (T_htp 120, T_host 19) から見ると、n=1 の matmul が遅くなるだけでは
  decode 全体は悪化する (短 run の 159.86 -> 366.27 ms/token が実例)。
- 残るレバー (Phase 91 で上限 13-14%) は据え置き: scheduler split ループ ~21 ms 等。今回は触っていない。

## 6. 質問

1. n=4 の 1.26-1.29 倍の利得を活かす `m=4` 専用の env を作る価値はあるか (decode には無関係)。
2. w8a8 n=1 のレバーはクローズでよいか (指示どおり NO-GO でクローズ)。
3. `HTP_MM_HMX_MIN_NROWS=4` の閾値自体は今回の実測と整合 (n=1 で 2x 遅い)。変更不要と考える。

## 7. 成果物と状態

| 物 | 場所 |
| --- | --- |
| 実装 (env ゲート) | `ggml/src/ggml-hexagon/{ggml-hexagon.cpp, htp-common.h, htp-kparams.cpp}` |
| perf ケース追加 | `tests/test-backend-ops.cpp` (Loyal 5 形状 x bs 1/4/8) |
| スクリプト | `iq2s-device-test/continuations/c92/` (p92_phase.sh, p92_tbo.sh, p92_bench1.sh, p92_short.sh, p92_ab.sh, 集計 py) |
| 生ログ | `c92/logs/` (probe.log, t92_off/on.log, tbo92-*, ab_*.log 60 本, short-s_*) |
| 本報告書 | `iq2s-device-test/continuations/c92/phase92-report.md` |

ブランチ `codex/c92-tq10-w8a8-n1` のコミット:
- `c7f20a21d` hexagon: env-gated TQ1_0 small-m w8a8 (Phase 92 experiment, default off)
- `aa369916e` tests: TQ1_0 Loyal decode perf shapes for the Phase 92 A/B
- `6aa66bcd9` docs(c92): phase 92 report (c91 scripts import + c92 scripts)
- 本 sha 追記が tip

最終 sha 追記前の tip: `6aa66bcd97750769a039804144307899db6faac3` (origin と一致)。
