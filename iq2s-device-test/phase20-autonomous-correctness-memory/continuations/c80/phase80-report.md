# Phase 80 報告書: 速度 A/B（新ライン vs fork 標準）

Device: Snapdragon 8 Elite Gen 5 (nubia Z80 Ultra), Hexagon HTP v81, 16 GB.
Host build: section 9.1 recipe, PREBUILT_LIB_DIR=toolv19_v81, GGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm.
Every device step ran through the NPU gate (`gate.sh with --project 27b`), rc 0 only.

## 1. 結論

- 判定は **B < C**。新ライン B は fork 標準 C より prefill で 1.82 倍、decode で 2.06 倍遅い
  （プロトコル通過 run の中央値。全 9 run の中央値でも 1.76 倍 / 1.84 倍で同じ向き）。
- **乗り換えは不可**。fork 独自ライン（標準 4 lib、splits 6）はまだ引退できない。
- B は素 master A より prefill 1.71 倍、decode 1.77 倍速い。splits 262 -> 73 の改善は
  速度にも出ている。4 型の PR の価値は速度の結果でも変わらない。
- C の優位はカーネルだけではない。C のグラフは **splits 6**、B は **73**、A は **262**。
  今回の実験はカーネル速度とグラフ構造の差を分離しない。32x4 系カーネルの
  上流流儀版だけでは 1.8 倍の差は閉じない可能性が高い。
- PR 本文は速度を主張していない。splits 73 という構造値の改善は別途確定しており、
  この結果で PR の価値は下がらない。

## 2. 安全性と測定前提

### 2.1 NPU ゲート

1 回のゲート保持で、常駐アプリ停止、暖機 1 run、9 run（A B C x3）、C の replay 検証、
復元まで実行した。ゲートの audit は次のとおり。

```
[2026-12-07 00:55:18] ACQUIRE project=27b pid=76299
[2026-12-07 01:13:12] RELEASE project=27b pid=76299
```

測定前後の `gate status` は §9 に添付する。exit 74 / 75 / 76 は出ていない。

### 2.2 常駐アプリ停止（前回までの swap 過多の原因）

この ROM では `dumpsys activity activities` に `topResumedActivity` がなく、Phase 53 の
runner は `P55_FOREGROUND unknown` -> `P55_KILL_SKIPPED no readable foreground, stopping nothing`
で**何も止めていなかった**。Phase 76-79 の全 run が swap 1 GB 超だった主因はこれで、
メモリ圧はモデルではなく常駐アプリだった。

Phase 80 では `p80_cleanup.sh` を追加し、Phase 53 の候補リストを前景判定なしで停止した。
画面はランチャー、通知シェードが開いた状態で、前景アプリはなかった。

- 停止前: MemAvailable 6,465,888 kB (6.2 GiB)、SwapFree 9,872,296 kB
- 停止後: MemAvailable 9,513,868 kB (9.1 GiB)、SwapFree 10,916,780 kB

以後の run はすべて MemAvailable 10 GiB 前後で開始した。

### 2.3 再起動しなかった理由

指示書の「端末再起動後」は実施していない。この端末の adb は 192.168.55.15:5555 の
TCP のみで、`persist.adb.tcp.port` は空、USB transport もない。`service.adb.tcp.port=5555`
は runtime property なので、再起動すると制御経路が戻らない危険がある。代わりに
「初回 run を本番に使わない」という Phase 60 の教訓を守り、A の replay run を暖機として
1 回捨てた。この暖機は swap 1.96 GiB、cap も 3,628,800 -> 1,785,600 に落ちたので、
除外対象として正しかった。

### 2.4 固定条件

- Model: `16c98021`, 9,259,510,912 B (`WANT_MODEL_BYTES`)。
- NGL 44、prompt 128 tokens、4 forwards、`P19_NO_EXTRA_BUFTS=1`、`OV=override-l57.txt`。
- 3 腕とも同じ `p53_run.sh` / `run53.sh` / `decode-probe-wait` / `libggml.so` / `libllama.so`
  を使い、**hexagon 4 lib だけを差し替えた**。Phase 79 と同じ方式で、比較対象は
  hexagon スタック（host lib + DSP skel）に限定される。
- 各 run の前に MemAvailable 5 GB / SwapFree 4 GB を待つ。全 run で満たした。

## 3. 3 腕の準備

| arm | source | build | sdot | splits |
|---|---|---|---|---|
| A: 素 master | upstream `d80eed8d8` | `build/c80a`、`BUILD_EXIT=0` | 1,120 GUARD PASS | 262 |
| B: 新ライン | `hexagon-iq-tiled` `976f09094`（`d80eed8d8` + 4 型 + docs） | `build/pr`（Phase 79 の既存 lib） | 1,120 GUARD PASS | 73 |
| C: fork 標準 | 端末の標準 4 lib | 既存 | n/a | 6 |

- A の負例: `GGML_CPU_ARM_ARCH=armv8-a` で sdot 0、guard exit 1。guard は機能している。
- B の `d80eed8d8..HEAD` は 5 commit（IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / docs）、
  21 files +2057/-25。tiled 部は Phase 79 の `codex/c79-act-row` と byte 同一。
- A の 4 lib: base `3002fc56`, cpu `77473392`, hexagon `1bb1b033`, skel `36a6cb2a`。
- B の 4 lib: base `b167a569`, cpu `812ad92d`, hexagon `de2a48b4`, skel `ba43cd4c`。
- C の 4 lib: base `d950aa96`, cpu `abecaf60`, hexagon `c9dadbde`, skel `cdc628a9`。

## 4. 測定プロトコル

- 1 gate hold: 暖機 1 run（A、replay）、本番 9 run（A B C / A B C / A B C）、
  C の replay 検証 1 run。run 間は連続実行とし、round-robin で熱ドリフトを
  3 腕に均等に当てた。
- 本番 9 run はすべて **noreplay**。暖機は replay で rc 0 / 4 tokens と合格したが、
  セッション script が `P80E_OUT` と `P80E_TOKENS_ALL` の同じ 4 id を二重に数えて
  mode 判定を誤り、noreplay に落ちた。9 run は同一モードで揃っている。C の replay
  検証は別途実施した（§7）。script は修正済み。
- cap: ベンダ cap は 1,785,600 kHz（cpu0）/ 1,497,600 kHz（cpu7）、最大は
  3,628,800 / 4,608,000。全 run が capped 状態で開始し、run 中に一時的な boost
  （cap0_max 2.1-3.2 GHz）が入る run があった。cap0/cap7 の start-end と
  cap0_max/cap7_min を §5 に記録する。
- swap 規約: 1 GiB = 262,144 pages。超えた run は比較不使用。
- cap 規約: cap0 start=end=1,785,600 かつ cap7 start=end=1,497,600 の run を比較。
  c3 だけが終了時に 1,670,400 / 768,000 へ落ちたので除外した。

## 5. 生値

### 5.1 時間と swap

| tag | arm | splits | prefill s | decode ms (4 fwd) | decode ms/token | swap GiB | swap ok | tokens |
|---|---|---|---|---|---|---|---|---|
| w0 | A | 262 | 73.5 | 3651 | 913 | 1.96 | no (暖機) | 4 |
| a1 | A | 262 | 81.0 | 2403 | 601 | 0.28 | yes | 4 |
| b1 | B | 73 | 57.8 | 1196 | 299 | 1.69 | no | 4 |
| c1 | C | 6 | 28.3 | 735 | 184 | 0.83 | yes | 4 |
| a2 | A | 262 | 88.0 | 2673 | 668 | 0.21 | yes | 4 |
| b2 | B | 73 | 52.5 | 1417 | 354 | 0.13 | yes | 4 |
| c2 | C | 6 | 35.2 | 771 | 193 | 1.35 | no | 4 |
| a3 | A | 262 | 89.0 | 2782 | 695 | 0.59 | yes | 4 |
| b3 | B | 73 | 50.5 | 1612 | 403 | 0.68 | yes | 4 |
| c3 | C | 6 | 29.9 | 786 | 196 | 0.62 | yes | 4 |
| creplay | C | 6 | 35.8 | 2566 | 642 | 1.41 | no (検証) | 4 |

### 5.2 メモリと cap

| tag | mem0 GiB | tz0 C | cap0 start-end | cap0 max | cap7 start-end | cap7 min | cap stable |
|---|---|---|---|---|---|---|---|
| w0 | 8.9 | 48.4 | 3628800-1785600 | 3628800 | 4608000-1497600 | 1497600 | NO |
| a1 | 10.2 | 48.0 | 1785600-1785600 | 2112000 | 1497600-1497600 | 1497600 | NO |
| b1 | 10.2 | 56.1 | 1785600-1785600 | 3187200 | 1497600-1497600 | 1497600 | NO |
| c1 | 10.2 | 58.0 | 1785600-1785600 | 1785600 | 1497600-1497600 | 1497600 | YES |
| a2 | 10.5 | 53.8 | 1785600-1785600 | 1785600 | 1497600-1497600 | 1497600 | YES |
| b2 | 10.3 | 54.6 | 1785600-1785600 | 1785600 | 1497600-1497600 | 1497600 | YES |
| c2 | 10.3 | 61.1 | 1785600-1785600 | 2496000 | 1497600-1497600 | 1497600 | NO |
| a3 | 10.4 | 53.8 | 1785600-1785600 | 1785600 | 1497600-1497600 | 1497600 | YES |
| b3 | 10.4 | 57.6 | 1785600-1785600 | 2227200 | 1497600-1497600 | 1497600 | NO |
| c3 | 10.5 | 59.6 | 1785600-1670400 | 2227200 | 1497600-768000 | 768000 | NO |
| creplay | 10.4 | 59.9 | 1670400-1670400 | 2227200 | 768000-768000 | 768000 | NO |

全 run の TOKEN id は `3404 / 3655 / 364 / 11` で一致した。arm ごとの logit は
A `22.215086`, B `22.1642494`, C `22.0793247`（step 0）で、arm 内では決定的。

## 6. 比較

プロトコル通過 run（swap <= 1 GiB、cap start=end 一致）の中央値:

| arm | runs | prefill s | decode ms/token | prefill vs C | decode vs C |
|---|---|---|---|---|---|
| A | a1, a2, a3 | 87.99 | 668.3 | 3.10x | 3.64x |
| B | b2, b3 | 51.50 | 378.6 | 1.82x | 2.06x |
| C | c1 | 28.35 | 183.6 | 1.00 | 1.00 |

- A vs B: prefill 1.71x、decode 1.77x（B が速い）。
- C の通過 run が 1 本なのは、c2 が swap 1.35 GiB、c3 が cap 終端低下で落ちたため。
  C の 3 本は prefill 28.3-35.2 s、decode 735-786 ms。最速の c1 を中央値に使っても、
  最も遅い c3 と比べても判定は変わらない。
- 参考（フィルタなし、9 run の中央値）: A 87.99 s / 668.3 ms、B 52.54 s / 354.2 ms、
  C 29.90 s / 192.7 ms。B/C は prefill 1.76x、decode 1.84x。同じ向き。
- 除外した b1（1.69 GiB）は 57.8 s / 299 ms、c2（1.35 GiB）は 35.2 s / 193 ms で、
  含めても B < C の向きは変わらない。

## 7. C 腕の replay 検証

- 端末の `libs/replay.txt` は別プロンプト用の `25358 11 198 760`（sha `430ca11e`）だった。
  今回の 128 token プロンプトの期待 id `3404 3655 364 11` を一時的に書き、
  sha `a73ed627831dd1d3173c7ee998bdb35f431d74ad6f6ff8843f7998d58bf027ce` を記録した。
- C の replay run: rc 0、exit 0、4 tokens、id は `3404 / 3655 / 364 / 11`、splits 6。
  標準 4 lib が参照トークンを再現することを確認した。
- 測定後に `replay.txt` を stock に戻し、sha `430ca11e` を再確認した。
- 暖機の A replay run も rc 0 / 4 tokens で合格している。A も参照 id を再現する。
- replay mode の時間は比較に使わない。creplay の decode は 2,566 ms で、C の noreplay
  3 本（735-786 ms）の 3.3 倍。cap も 1,670,400 / 768,000 と低い。原因は特定していないが、
  replay 経路の時間は参考値にもしない。

## 8. 解釈（乗り換え 3 択）

**B < C** を選ぶ。prefill で 1.8 倍、decode で 1.8-2.1 倍の差は run 間のばらつき（同一 arm で最大 24-35%）より
明確に大きい。測定不成立ではない（通過 run があり、フィルタなしでも同じ向き）。

分解:

- **prefill**: C 28-35 s、B 50-58 s、A 81-89 s。B は A の 1.7 倍速いが、C の 1.8 倍遅い。
- **decode**: C 184-196 ms/token、B 299-403 ms/token、A 601-695 ms/token。
  差は decode の方が大きい。
- **構造**: splits は A 262、B 73、C 6。C は 6 submit で流す。B は 73 分割で、
  submit / DMA / sync のオーバーヘッドが decode の支配要因になり得る。
- **カーネル**: C は 32x4 系、B は 32x1/32x2。今回の実験は構造差とカーネル差を分離しない。
  したがって「32x4 の上流流儀版を入れれば 1.8 倍が閉じる」とは言えない。次の follow-up は
  (a) fork 側の graph fusion / op 対応を上流へ移す、(b) splits を揃えた条件で per-op の
  カーネル時間を測る、の順が妥当。
- **PR の価値**: B は A より 1.7 倍速く、splits 73 は素 master 262 の構造改善。速度の
  結果は PR を否定しない。PR 本文の主張（速度を主張しない）も変える必要はない。

## 9. 安全確認

- 端末の標準 4 lib は測定後に復元され、sha256 が一致した:
  base `d950aa96`, cpu `abecaf60`, hexagon `c9dadbde`, skel `cdc628a9`。
- `replay.txt` は `430ca11e` に復元。`ps -A | grep decode-probe` は 0 件。
- ホスト側に llama プロセスなし。main worktree の未コミット 9 ファイルは不変。
  `hexagon-iq-tiled` は不変。
- `gate status` 測定前:

```
== NPU gate status 2026-12-07 00:55:10 ==
lock:   free
token:  (none)
mem:    MemAvailable=6 GB (6425816 kB)
```

- `gate status` 測定後:

```
== NPU gate status 2026-12-07 01:21:00 ==
lock:   free
token:  (none)
mem:    MemAvailable=9 GB (10243992 kB)
```

## 10. 成果物と次

- `codex/c80-speed`: `p80_build.sh`, `p80_guard.sh`, `p80_push.sh`, `p80_cleanup.sh`,
  `p80_evid.sh`, `p80_session.sh`, `p80_analyze.sh`, この報告書、`logs/`。
- ホストの `libs/up80a|b|c` と `build/c80a|c80aneg` はコミットしない（バイナリ・ビルド成果物）。
- 次フェーズ候補: 上流流儀の 32x4 カーネル、graph fusion / op 対応の移植、
  splits を揃えた per-op 測定。NGL 掃引は今回の比較可能性を優先して実施していない。
