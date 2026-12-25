# iLLaDA-8B x Hexagon W8.5: m粒度64仮説の検証 (M128/M192追加)

実施: DSH / 検証・判定: Vibe
実施日: 2026-12-26 (JST)
ブランチ: `codex/llada-w0-arch` / 開始HEAD: `1b261c2136e16a55dd777cb345bf40c63e6d3205`
コード変更なし。実機操作は `--project llada --min-mem 7` のgate内、既存llada-token-probeフラグのみ。

## 0. 結論

**事前凍結基準により、m粒度64仮説（M160低下の主因はceil(160/64)=3タイルのパディング）は棄却された。**

同じsessionのM64実測を基準にしたprimary 3run平均（repack後 4,551,081,984B ÷ per-forward）:

| M | n_forward | mean per-forward ms | repack GB/s | M64比 |
| ---: | ---: | ---: | ---: | ---: |
| **64** | 32 | 95.335 | **47.74** | 1.000 |
| **128** | 32 | 112.765 | **40.36** | **0.845** |
| **192** | 32 | 136.904 | **33.24** | **0.696** |
| 160 | 96 | 124.264 | 36.62 | 0.767 |

- 仮説確定条件 `M128 >= M64 x 0.9 かつ M192 >= M64 x 0.9` は **不成立**（双方とも下回る）。
- 棄却条件 `M128 < M64 x 0.8 または M192 < M64 x 0.8` は **成立**。**M192/M64 = 0.696 < 0.8**。
- **M128/M64 = 0.845 は 0.8-0.9 の中間帯**であり、M128だけを見れば「両寄与」。M192は明確にM64級ではない。OR条件成立のため、事前凍結どおり **パディング仮説棄却 -> DMA/プリフェッチ隠蔽側を本命** とする。M128をM64級と丸めない。
- 仮説が正しければ同じパディング0の **M128とM192はほぼ同等** のはずが、**M192/M128 = 0.824**（M192の方が約17.6%遅い）。補助判定どおり、タイル数自体の増加に伴う別要因（TCM/L2容量、DMA発行回数等）の関与を示唆する。
- 熱の混入を疑い、深冷後の同一gate追加確認（M64/128/192を各1回、開始nsphmx 38.6-39.4C）を実施。絶対値は3-5%速くなったが、M128/M64=**0.839**、M192/M64=**0.702** で同じbranch。**判定は熱artefactではない**。
- primaryでM192 r2だけ146.58msと遅かった（他は131.30/132.83ms）。r2は開始nsphmxが最高49.4Cで、pswpout +188,745 pagesもあった。ただし**r2を除いてもM192/M64=0.722**、medianでも0.722で <0.8。結論は変わる。
- **kernel class: M128/M192の両方で全MUL_MAT重みはHMX、HVX GEMVは0回、225/225 weightsを各forwardで確認。** M64もW8.4で全HMX確認済み。テストしたM64/128/192/160はすべてHMXであり、LFM3のHVX M=1（66-69GB/s）とは直接比較できない事実は変わらない。
- `M160/M128` は0.907。パディングのみの仮説の参考値160/192=0.833とは一致しない（仮説棄却済みのため補助資料）。
- **MemAvailable注意**: run中最小はprimary **3.22GiB**（m160_r2）、cold 3.99GiB。primary 11/11 run、cold 3/3 runで7GiBを割った。ただし4.29GiBモデルが載るため、W8.4でも全12run中最小4.28-4.84GiBと同様だった。OOM/alloc失敗は0で全run完走。**指示の「7GB割れが頻発するなら停止報告」に字義通り該当する可能性があるため、Vibeの判断を仰ぐ**。gate取得は `--min-mem 7` を満たした（main取得時8.93GB、cold 8.87GB）。

## 1. 開始前確認

- 開始HEAD `1b261c213`、worktree clean。前回W8.4からソース・probe・Box・07-production-presetは不改変。
- 指示されたPR投稿は、02:34に「まだ」との回答。こちらから作業を妨げない旨を確認し、所有者が「まだですがやっていいです」と明示したため着手した。PRレーンへの干渉はしていない。
- `/data/local/tmp/llada` は存在（W8.4復元分）。preflightで probe d33e2bb8... / libllama 05acfd41... / IQ4_XS c219c4e3... を再確認。libggml-cpu.so hash 84a767b6... と `sdot` 1,120件も確認。
- 開始時screen: `screen_off_timeout=30000`, `stay_on_while_plugged_in=15`, `mWakefulness=Awake`。W8.4 restorescreenは0だったが、W8.5開始時は15だった（外部変更、原因不明）。15をoriginalとして保存し、最終的に同じ30000/15へ戻した。最終は `Dozing`。
- 開始時MemAvailable 6.87GB。所有者の先行許可済みcleanup（`am kill-all` + `pm trim-caches`）をgate内で1回実施し、9.12GBへ回復してから `--min-mem 7` の測定に入った。
- 全日程・全device操作はgate内。`--timeout` は不使用（個別adb shellの1800s timeoutのみ）。root・GUI profiler・クロック読み取り・DCVS書き込み・品質判定・新規量子化なし。

## 2. Task P: host preflight（M64再現、M128、M192）

W8.4採用ベース: 空prompt（n_input=8, prompt token8）、algorithm0、`--diffusion-step-skip high-noise`、steps32、block=ub/2、temp0、top-k0、top-p1.0、seed1234、`-n1`、`-ngl33 -t16 -b160`。

| target | -ub | block | -c | -b | n_input | n_forward | n_generated | n_output |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M64 (W8.4再現) | 64 | 32 | 192 | 160 | 8 | **32** | 64 | 56 |
| M128 | 128 | 64 | 192 | 160 | 8 | **32** | 128 | 120 |
| M192 | 192 | 96 | 256 | 160 | 8 | **失敗** | - | - |
| **M192 採用** | 192 | 96 | 256 | **192** | 8 | **32** | 192 | 184 |

- M192の初回(-b160)は step0 で `get_sub_batch: failed to add token 5 at index 160 (error -1, n = 192)` により失敗。ub192 > n_batch160 が原因。**`-b 192` へ上げるだけで c256 は正常動作**し、n_forward=32、early_stopped=false、hashなし。`-c224`等の代替は不要だった。**bはM192のみ192へ変更**し、W8.4のb160を維持した他の点と分けて明記する。
- host各点は1回ずつ。n_forwardはdevice primary 3runでも32/32/32、M128/M192とも安定再現。M64はW8.4のn_forward32を再確認。
- hostログ: `D:\llada-w0\logs\w85_host_preflight_m64.json` / `m128.json` / `m192.json` / `m192_b192.log`（失敗時の元ログは `m192.log`）。 
- M192のc256採用で、M128/M64のc192とcontextだけが増える。c256は正常にload・生成できた。

### 採用構成（primary）

- **M64**: empty prompt、`-ub64`, block32, steps32, algorithm0, `--diffusion-step-skip high-noise`, `-c192 -b160`.
- **M128**: empty prompt、`-ub128`, block64, steps32, algorithm0, skip high-noise, `-c192 -b160`.
- **M192**: empty prompt、`-ub192`, block96, steps32, algorithm0, skip high-noise, `-c256 -b192`.
- **M160**: math prompt、`-ub160`, block32, steps160, algorithm4, `--diffusion-greedy --diffusion-early-stop`, `-c192 -b160`。hash錨 `dbb36f69...`。

## 3. Task A: 同一session交互、primary 11 run

指示書の列挙順序どおりに行った: **64,128,192,160,64,128,192,160,64,128,192**。M64/128/192は各3run、M160は明記された順序のとおり2run（M1602周可）。全run rc0、stats OK。M160は2runとも hash `dbb36f69...` 一致、n_forward96/n_input32。M64 hash `8aac57d9...`、M128 `5d465241...`、M192 `d8b3c8dc...` は各点3run同一（参考）。

| # | run | n_forward | per-forward ms | repack GB/s | tensor GB/s | hash先頭8 |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | m64_r1 | 32 | 93.93 | 48.45 | 45.65 | 8aac57d9 |
| 2 | m128_r1 | 32 | 110.96 | 41.02 | 38.64 | 5d465241 |
| 3 | m192_r1 | 32 | 131.30 | 34.66 | 32.66 | d8b3c8dc |
| 4 | m160_r1 | 96 | 122.06 | 37.28 | 35.13 | dbb36f69 |
| 5 | m64_r2 | 32 | 95.93 | 47.44 | 44.70 | 8aac57d9 |
| 6 | m128_r2 | 32 | 112.21 | 40.56 | 38.21 | 5d465241 |
| 7 | m192_r2 | 32 | 146.58 | 31.05 | 29.25 | d8b3c8dc |
| 8 | m160_r2 | 96 | 126.46 | 35.99 | 33.90 | dbb36f69 |
| 9 | m64_r3 | 32 | 96.15 | 47.34 | 44.60 | 8aac57d9 |
| 10 | m128_r3 | 32 | 115.13 | 39.53 | 37.24 | 5d465241 |
| 11 | m192_r3 | 32 | 132.83 | 34.26 | 32.28 | d8b3c8dc |

per-forward = `(total_time_ms - sampling_total_ms) / n_forward`、sampling_totalはprinted sampling/step x steps(32)。`n_forward`はprobe JSONのstep_tokens長=32/96。M128/M192は `-c192/-c256`、`-b160/-b192` の実測cmdlineを各runに保存。

### Primary集計と事前凍結基準

| M | 平均 per-forward ms | median ms | repack GB/s (平均per-forward基準) | tensor GB/s | 3runの幅 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 64 | 95.335 | 95.931 | **47.738** | 44.976 | 93.93-96.15 |
| 128 | 112.765 | 112.210 | **40.359** | 38.024 | 110.96-115.13 |
| 192 | 136.904 | 132.831 | **33.243** | 31.319 | 131.30-146.58 |
| 160 | 124.264 | 124.264 | **36.624** | 34.505 | 122.06-126.46 |

- **M128/M64 = 0.84543**, **M192/M64 = 0.69636**。`0.9 x M64 = 42.964 GB/s`、`0.8 x M64 = 38.190 GB/s`。M128は0.8以上0.9未満、M192は0.8未満。
- `M128>=0.9 M64 && M192>=0.9 M64` は false。**`M128<0.8 M64 || M192<0.8 M64` は true (M192)**。事前凍結の第二branch: **パディング仮説棄却、DMA/プリフェッチ隠蔽が本命**。
- M128は中間帯「両寄与」として正直報告する。M192だけでも棄却条件を満たし、M128が0.845であることを根拠に「仮説確定」とはしない。
- **M192/M128 = 0.82368**。パディング0同士なら同等の期待に反し、M192が約17.6%遅い。タイル数増加に伴うTCM/L2容量・DMA発行等の差を示唆。
- W8.4実測M160/M64=0.7924、今回0.7672。同じ方向。参考の「仮説確定ならM160/M128≈0.833」に対して今回M160/M128=0.9075であり、単純パディング仮説の追加支持にはならない。
- 感度: r2を除いたM192平均132.065ms -> 34.461GB/s -> M64比**0.7219**。median比**0.7222**。M128 median比0.8545。どの見方でもM192<0.8、M128は0.8-0.9で不変。

## 4. 追加deep-cool確認（熱混入の切り分け）

primary M192 r2は146.58msと、r1/r3 (131.30/132.83) より約11%遅かった。r2の開始nsphmxは49.4C（他42.7/46.8）で最高、かつpswpout +188,745 pages (約737MB) を記録した。**熱/スワップの混入を完全には否定できなかったため、指示の「熱が疑われる場合は追加run」に従い、別gateで深冷後の同一session確認を3run追加した**（primary集計には混ぜない）。

- 冷却: nsphmx 4本の最大値が **<=40C** になるまで待つ。一度38Cを目標にしたが、idle floor 39-40Cで305秒タイムアウト（測定runなし、gate exit97）。40Cへ変更し、各run前に39-40Cまで待ってから開始（合計wait 6-13秒/回）。開始時nsphmx meanは38.6-39.4C。
- 深冷session3runを同じgate内で64 -> 128 -> 192の順に実施。全run rc0、n_forward32。

| run | per-forward ms | repack GB/s | tensor GB/s | 開始nsphmx C | max nsphmx C | hash先頭8 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| m64_cold | 90.961 | 50.033 | 47.138 | 39.4 | 89.2 | 8aac57d9 |
| m128_cold | 108.402 | 41.984 | 39.554 | 38.9 | 97.7 | 5d465241 |
| m192_cold | 129.639 | 35.106 | 33.075 | 38.6 | 104.2 | d8b3c8dc |

- 深冷後は絶対値が4-5%速い（M64 -4.6%, M128 -3.9%, M192 -5.3% vs primary mean）。しかし **M128/M64=0.83911**, **M192/M64=0.70165** で、primaryの0.84543/0.69636とほぼ同じ。冷やしてもM128は0.9未満、M192は0.8未満のまま。**熱artefactではなく、同じ「パディング仮説棄却」branch**。
- 熱/スワップは絶対速度の数%を動かし得るが、事前凍結branchを反転させない。正式判定はprimary 3run平均、coldは確認材料として併記。

## 5. Task B: kernel class確認（速度集計外）

`GGML_HEXAGON_VERBOSE=1` + `--verbose` をM128とM192で各1回。M64はW8.4で全HMX確認済み、再実行不要。両runとも n_forward32、rc0、hashはspeedと一致。**速度集計には不使用**。

| target | execute-op/forward | MUL_MAT_weight_refs/forward | unique weights | 全MUL_MAT kernel | HVX count |
| ---: | ---: | ---: | ---: | --- | ---: |
| 128 | 358 | 225 | 225 | すべて hmx-* | **0** |
| 192 | 358 | 225 | 225 | すべて hmx-* | **0** |

- 1forwardの内訳（M128/M192で同一）: `MUL_MAT_NX` 32回 `hmx-w8a8+norm`、`MUL_MAT+ADD` 63回 `hmx-w8a8`、`MUL_MAT_NX_SWIGLU` 32回 `hmx-w8a8+norm`、`MUL_MAT` 2回 `hmx-w8a8`。MUL_MAT系op合計129/forward、weight参照225/forward。
- verbose参考per-forward（非採用）: M128 122.64ms、M192 142.18ms。同じくM192の方が遅く、M128<0.9/M192<0.8の方向を変えない。

## 6. 熱・メモリ記録（全run）

`nsphmx` 4本の開始時平均 -> 最終sample平均、run中最大、battery thermal zone開始->最終（C）。MemAvailableはmetricsのbefore -> afterとrun中clock最小（kB）。表はprimary11 runとcold3 run。単位はCまたはkB。

| run | nsphmx start -> end (mean4) | nsphmx max | battery start->end | MemAvail before -> after kB | run中min kB | peak_swap kB | pswpout delta pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m64_r1 | 42.3 -> 65.9 | 91.9 | 37 -> 37 | 8,951,704 -> 9,869,940 | 4,747,980 | 54,400 | 145,078 |
| m128_r1 | 43.0 -> 62.2 | 103.8 | 37 -> 37 | 9,795,472 -> 9,780,624 | 4,319,484 | 0 | 0 |
| m192_r1 | 42.7 -> 67.4 | 104.6 | 37 -> 38 | 9,941,552 -> 9,966,320 | 4,442,856 | 0 | 0 |
| m160_r1 | 42.2 -> 101.2 | 105.0 | 38 -> 38 | 9,967,520 -> 5,655,748 | 4,255,156 | 0 | 0 |
| m64_r2 | 44.9 -> 58.9 | 90.7 | 39 -> 39 | 9,699,132 -> 9,974,244 | 4,291,524 | 16,000 | 95,479 |
| m128_r2 | 44.2 -> 83.2 | 101.5 | 39 -> 39 | 9,951,048 -> 8,425,960 | 4,711,968 | 0 | 0 |
| m192_r2 | 49.4 -> 82.4 | 104.6 | 39 -> 39 | 9,908,432 -> 9,734,316 | 4,436,340 | 54,656 | 188,745 |
| m160_r2 | 49.5 -> 69.0 | 104.2 | 40 -> 40 | 8,339,180 -> 9,808,936 | **3,379,716** | 54,144 | 323,660 |
| m64_r3 | 48.1 -> 71.8 | 91.9 | 41 -> 41 | 9,676,376 -> 9,723,340 | 4,167,952 | 0 | 0 |
| m128_r3 | 47.2 -> 69.0 | 104.2 | 41 -> 41 | 9,592,432 -> 9,588,324 | 4,173,216 | 0 | 0 |
| m192_r3 | 46.8 -> 75.6 | 103.8 | 41 -> 41 | 9,486,576 -> 9,912,060 | 4,004,308 | 54,656 | 112,723 |
| m64_cold | 39.4 -> 84.5 | 89.2 | 37 -> 37 | 9,082,456 -> 9,643,136 | 4,185,472 | 54,144 | 139,910 |
| m128_cold | 38.9 -> 71.7 | 97.7 | 37 -> 37 | 9,657,336 -> 7,271,172 | 4,242,164 | 0 | 13,818 |
| m192_cold | 38.6 -> 64.7 | 104.2 | 37 -> 37 | 9,714,684 -> 9,702,044 | 4,316,612 | 0 | 0 |

- **run間冷却**: 全run後に5秒以上待ち、`current nsphmx max <= max(50C, 直前run max - 20C)` を待って次run開始。mainの各待ちは6-7秒、開始時42-54C、直前max90.7-105C。全13待機成功。coldは上記のとおり<=40C待ち。時間は `cooldown.tsv` / `cold_wait.tsv` に全記録。
- **battery**: main開始/終了はAC powered true/Charging、level90->90%、dumpsys temp37->42C。cold開始37C/Charging、終了37C/AC false/Discharging、level89%（cold中に給電stateが変化）。battery thermal zoneは37-41C。
- **MemAvailable**: gate取得時 main 8.93GB/cold8.87GB（--min-mem7）。run中最小はprimary 3.38GB (m160_r2)、cold 3.99GB。primary11/11、cold3/3で7GBを割った。メモリ解放は各run後戻り、OOM/alloc失敗なし。W8.4も全run4.28-4.84GBで同様に7GB割れしていた。**「頻発」の停止条件への該当可否をVibeが確認する必要がある**。
- peak_swap/pswpoutが非0のrunは表のとおり。m192_r2だけがM1923runの中で例外（146.58ms、pswpout188,745 pages、peak_swap54,656kB）。M192のr2除外/median/coldいずれでもM64比<0.8は不変。

## 7. 検証・gate・障害

- 全speed run rc0、n_forward32/32/32/96、hash錨M160 2runともdbb36f69一致。verbose2runもn_forward32、hash一致。hashはM64/128/192各3run同一（参考）。
- main session gate log snapshot **32件すべて** `HELD project=llada` / token llada。cold confirmationは **12件中11件**が有効なheld/llada（直前の確認）。残り1件は3run完了後に画面をDozingへ戻した後のstatus取得で、lock HELDのまま `token:(none)` / `mem:端末到達不能`。
- cold gateはexit0で終了、GATE_LOST/GATE_TIMEOUTは0。gate release後のlive status 2026-12-26 03:24:34 JSTは `lock: free`, `token: (none)`, `mem: 端末到達不能（adbを確認）`。**画面Dozing後にTailscale/USB両serialで端末がadb到達不能**になった。状態変更・測定はそこで終了。gate lockはfree。
- screen: 開始Awake/timeout30000/stay15、final restoreでtimeout30000/stay15、`mWakefulness=Dozing`。W8.5開始時はW8.4で設定した0ではなく15だった（外部変更らしい）。15をoriginalとして戻した。最後にadbが切断されたためその後のlive Awake確認は未実施。
- W8.5報告のsnapshot検証: [w85-20261226-gate-status-validation.json](evidence/w85-20261226-gate-status-validation.json)。
- 逸脱:
  1. PRは指示の前提時点で未完了。所有者の明示許可「まだですがやっていいです」で実施。PRレーンは触っていない。
  2. host M192の初回-b160失敗（get_sub_batch index160）-> **-b192**へ変更してc256成功。c224は不要。
  3. 深冷target38Cはidle floor39-40Cのため305秒でtimeout・runなし（gate exit97）。target40へ変更して再実施。失敗待機ログは別途保存、測定データは不使用。
  4. `run中MemAvailable`が7GB割れ（上記）。OOMなしで完走したが、停止条件の解釈はVibeに委ねる。
  5. 開始screen stay_on=15をoriginalとして保存・復元。最終Dozing後にadb到達不能になった。
  6. host preflight M192採用のb192はW8.4のb160から変更。M128/M64はb160のまま。contextは指定どおりM128=192、M192=256。
  7. 追加cold3runは熱確認用で、primary 3run平均には混ぜていない（same session内の別gate）。
  8. 反復タイミング/熱のためM192r2は遅いoutlier。除外せずprimaryに含め、除外/median/coldの感度を併記。
- ソース・probe・Box・07-production-presetは不改変。変更は `llada-htp/phase08-diag/` の文書・evidence・スクリプトのみ。

## 8. Evidence

- [w85-20261226-m-granularity.json](evidence/w85-20261226-m-granularity.json): 全runのM/n_forward/per-forward/両帯域名/hash/熱前後+max/MemAvail下限/swap/kernel class/採用構成/host preflight/事前凍結判定。
- [w85-20261226-gate-status-validation.json](evidence/w85-20261226-gate-status-validation.json): gate snapshot検証。
- `evidence/w85-20261226-device/`: 生データ（primary11、cold3、verbose2、cooldown.tsv、cold_wait.tsv等）。
- `evidence/w85-20261226-host-preflight/`: host preflight JSON/log、M192 b160失敗ログ含む。
- `evidence/w85-20261226-logs/`: main/cold/failed-cold/final-status gate logs、battery等。
- scripts: [23_w85_analyze.py](scripts/23_w85_analyze.py), [24_w85_validate_gate_snapshots.py](scripts/24_w85_validate_gate_snapshots.py), [86-w85-run-probe-device.sh](scripts/86-w85-run-probe-device.sh), [90..95 W8.5 scripts](scripts/).
