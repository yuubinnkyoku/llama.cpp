# W8.3: M=1 重みストリーミング帯域の診断 - STOP at host preflight

実施: DSH / 検証・判定: Vibe
実施日: 2026-12-25 JST
ブランチ: `codex/llada-w0-arch` / 開始 HEAD: `de2bcd5f1a24af0666d81f8c0e2fb225516e6ef0`

## 0. 結論: 実機測定に進まず停止

**指示書の M=1-2（または緩和版 M=3-4）canvas は、変更禁止の既存 `llada-token-probe` フラグでは構成できなかった。** 指示書の「それも不可能なら停止報告」に該当する。

実機アクセス（adb / gate / 画面）は一切していない。新しい実測値は0件であり、M=1帯域、M=160錨、kernel class、候補A/Bの判定は**未取得・判定不能**。これは負の性能結果ではなく、**設定前提が成立しなかったための停止**である。

Host preflight (`-p A`, `-ub 2`, `-ub 4`, block1, steps32, n1) では `n_input=9`、`max_length=2/4`、`n_forward=0`、`Error: diffusion generation failed`。指示書の `-ub160` を文字どおり使うと `steps % num_blocks == 0` の assert で終了した。理由は以下の3つの実装事実の組合せ:

1. `-n 1` は `params.n_predict` を設定するが、diffusion CLI は `n_predict` を使わない。
2. `diffusion_params.max_length` は `params.n_ubatch` から設定される。よって canvas を縮める既存フラグは `-ub`（指示書では160固定）しかない。
3. `enable_chat_template` が default true。`-p A` は chat template を通って **9 tokens**（`<[BOS]>user\nA<[EOS]><[BOS]>assistant\n`）になる。空 prompt でも **8 tokens**。モデルの `add_bos_token=false` は、template が明示的に BOS token を出すことを防がない。したがって、M=2/4 では `max_length <= n_input` の早期returnになり forward が1回も回らない。

指示書の「prompt1 tokenになることをログで確認」を host で行った結果が逆で、最小の n_input は8だった。**canvas 3-4へ緩めても不可能**であり、既存フラグで実際に最低限成立するのは n_input=8の空promptで max_length>=9を許す場合になる（未測定・要別指示）。

## 1. Host preflight の実測結果

実行 binary: `D:\llada-w0\build-w0-probe\llada-token-probe.exe`（SHA256 `a8c173ace633b76734ffc88d986d54aa29e3cb7ce13aa010c8220ecf166d0274`）。host build は GPU なしの warning を出すため、**CLI受付・token数・canvas/Fwd数の確認専用**。host の実行時間は速度測定に不使用。全 log/JSON は [evidence/w83-20261225-host-preflight/](evidence/w83-20261225-host-preflight/) に保存。

| attempt | prompt | n_input | max_length (-ub) | block_length | steps | n_forward | 結果 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| default template, `-n1` | A | 9 | 2 | 1 | 32 | 0 | `max_length <= n_input` で generation failed |
| same, M=4へ緩和 | A | 9 | 4 | 1 | 32 | 0 | 同じく failed |
| 最小prompt候補 | 空 | 8 | 2 | 1 | 32 | 0 | 同じく failed |
| 指示書どおり `-ub160` | A | 9 | 160 | 1 | 32 | n/a | `diffusion.cpp:235: GGML_ASSERT(params.steps % num_blocks == 0) failed` (exit -1073740791) |
| `--override-kv tokenizer.chat_template=...` を追加 | A | 9 | 2 | 1 | 32 | 0 | template override は効かず同じ n_input9 |
| 参考: M<=4を外した最小緩和 | 空 | 8 | 9 | 9 | 32 | **2** | 生成は完了したが32 forwardではなく2 forward（採用しない） |

Prompt A の input token は `[0, 4169, 326, 160, 2, 0, 712, 14300, 326]`。Tokenizer で decode すると `<[BOS]>user\nA<[EOS]><[BOS]>assistant\n`。空promptは `[0, 4169, 326, 2, 0, 712, 14300, 326]`（8 tokens）。

その他の既存フラグでの template 無効化も試したが、diffusion example では argument として拒否された:

- `--no-conversation` -> `error: invalid argument: --no-conversation`
- `--in-prefix-bos` -> `error: invalid argument: --in-prefix-bos`
- `--in-prefix` / `--in-prefix=` -> `error: invalid argument: --in-prefix` / `--in-prefix=`
- `--chat-template` -> `error: invalid argument: --chat-template`
- `--chat-template-kwargs` -> `error: invalid argument: --chat-template-kwargs`
- `--jinja` -> `error: invalid argument: --jinja`
- 環境変数 `LLAMA_ARG_CHAT_TEMPLATE` に単純templateを設定した場合も host の n_input は9のまま（`format_input_text` が `common_chat_templates_init(model, "")` を呼び、CLIの値を使わない）。

host の追加ログも [evidence/w83-20261225-host-preflight/](evidence/w83-20261225-host-preflight/) に保存済み。

## 2. 該当コード（読み取りのみ）

| 場所 | 内容 |
| --- | --- |
| `common/arg.cpp:1649-1658` | `-n/--predict` は `params.n_predict` に代入するだけ。 |
| `common/arg.cpp:1666-1670` | `-ub/--ubatch-size` が `params.n_ubatch` を設定。 |
| `examples/diffusion/diffusion-cli.cpp:283` | `diff_params.max_length = params.n_ubatch;`。`-n` は canvas に影響しない。 |
| `examples/diffusion/diffusion.cpp:144-145` | `max_length <= n_input` なら `n_generated=0` で即return。 |
| `examples/diffusion/diffusion.cpp:233-235` | `max_length % block_length == 0` と `steps % num_blocks == 0` を assert。 |
| `common/common.h:690` | `enable_chat_template = true` が default。 |
| `examples/diffusion/diffusion-cli.cpp:75-99` | `format_input_text` は true のとき user message を chat template で包む。 |
| `common/arg.cpp:1935-1955` | `enable_chat_template=false` にできる既存フラグは `--in-prefix-bos` / `--in-prefix` / `--in-suffix`。3つとも `LLAMA_EXAMPLE_COMPLETION` 専用で、host で diffusion には invalid と確認。 |

`--override-kv tokenizer.chat_template=str:{{ messages[0]['content'] }}` は host で受け付けられたが、diffusion CLI は `model_params.kv_overrides` を `params.kv_overrides` から設定していないため、入力 tokens は変わらなかった（n_input9のまま）。これも template 無効化の逃げ道にならない。

## 3. 実機測定をしなかったこと / 未取得項目

- Task A の M=1-2 帯域: **0 run**（per-forwardなし、GB/sなし）
- Task B の M=160 `dbb36f...` 錨: **0 run**
- Task C の `GGML_HEXAGON_VERBOSE=1` kernel class: **0 run**
- hash、battery温度、nsphmx、MemAvailable、per-forward、kernel classの新規記録: **なし**
- 各gate status snapshot: **なし**（gate未使用。実機に触れていないため）
- 事前凍結の ≥60 / <=45 / 45-60 判定: **適用しない**（データなし）
- 実機 push、screen変更、root、clock読み取り、新規量子化、品質判定: **なし**

このため `w83-20261225-m1-analysis.json` の `device_use.formal_runs` は空、`not_measured` に理由を明記している。W8.1/W8.2からの既存値はここでは再測定していない。

## 4. 進めるために必要な判断（Vibeへ）

1. **M<=4以外の緩和を明示する**。Hostで試した空prompt n_input=8, `-ub 9 --diffusion-block-length 9 --diffusion-steps 32` は生成完了したが **n_forward=2** で、指示書が想定する32 forwardにはならなかった（step callbackが早期に終了する）。これは指示書の M<=4 条件を外し、さらにper-forward平均分母の設計もやり直す必要がある。**実機では未測定**。prompt Aならn_input9なので max_length>=10が必要（未試行）。
2. **既存フラグで template を無効化する方法を追加指示する**。現状、上記3つの completion専用フラグ以外に既存のtemplate無効化経路がない。
3. あるいは別指示として、`-n`をcanvasに反映する等のprobe/CLI改修を認める（本Wではコード変更禁止のため未実施）。

## 5. Task D（optional, PC only）: FORCE_RELEASE 突合

**結果: 実行者は特定できなかった。** 記録は「未特定の呼び出し元が明示的に `gate release --yes` を実行し、gate.sh process PID2550が解放した」ところまで。

- `D:\npu-gate\audit.log:3421`: `[2026-12-20 23:12:36] FORCE_RELEASE pid=2550 victim_project=27b`
  - 指示書の「2026-12-21 23:12:36」は日付が1日ずれている。`audit.log`とlock snapshotの実時刻は **2026-12-20 23:12:36 JST**。
- 直前: `[2026-12-20 23:06:22] ACQUIRE project=27b pid=968 ownerid=968.1797775581`
- 直後: `[2026-12-20 23:12:40] ACQUIRE project=llada pid=1024 ownerid=1024.1797775587`
- Snapshot `D:\npu-gate\.lock.released.1797775956.2550\` の内容: `project=27b`, `pid=968`, `ownerid=968.1797775581`, `since=1797775582`。heartbeat fileの最終更新は **23:11:55**（releaseの41秒前）。
- これは自動stale回収ではない。`gate.sh` の自動回収は `AUTO-STEAL` としているが、ここは `FORCE_RELEASE` で、`cmd_release()` の `.lock.released.*` 経路。`D:\npu-gate\gate.sh:276-282` の audit は `pid=$$` として **gate.sh 自身のPID** を記録するだけで、呼び出し元の user/process/cmdline/reasonを記録しない。
- W4の既報告 `llada-htp/phase04-speed/evidence/w4-incidents.md:19-23` は「lladaは `gate release --yes` を実行していない。当該行も観測していない。actor/reason不明」とする。phase04-speed の `.sh` を再検索して `release --yes` / `gate.sh release` は **0件**。llada側の記録と矛盾しない。
- Windows Security / PowerShell / Windows PowerShell のevent logを23:12:25-23:12:50で照会したが、該当eventは取得できなかった。アクセス可能なPSReadLine/bash historyは最終更新が12/05と11/23で、release commandの記録はない。
- **結論: 未特定の呼び出し元が明示的releaseを実行。PID2550はgate.shのPIDであってactorのPIDではない。lladaを結びつける積極的証拠はなく、実行者・理由は依然不明。** 27b側の個別ログ/ターミナル履歴など、現在アクセスできない記録が残る可能性はある。

## 6. 規律・逸脱

- 本Wは host preflight の途中で指示書の停止条件に該当したため、実機操作を一切していない。adb / gate / screen / clock / root / GPU profilerは未使用。したがってgate statusは取得していない。
- 試したのは host の probe CLI のみ。host buildはGPUなしで、時間値は全て参考外。既存フラグの組合せだけで試した。ソース、probe、Box、07-production-presetは不改変。
- Host preflightのうち、指示書の `-ub160` 実行は `GGML_ASSERT` により異常終了した。これは実機ではなくhostの短いpreflightであり、ソース・モデルの破損ではない。
- `--override-kv` のtemplate overrideはresultに変化がなかった。これは `diffusion-cli.cpp` が `model_params.kv_overrides` を転送していないことによる（読み取りで確認）。設定を変える作業はしていない。
- TaskDの日付は指示書と実auditで1日違うため、実auditの日付で記載した。実行者は特定不能のまま。
- W8.3の回答は「判定不能・実測前停止」。性能の負の結果として扱わないこと。新しい指示（M>=9を許すか、CLI改修か）が必要。

## 7. Evidence

- [w83-20261225-m1-analysis.json](evidence/w83-20261225-m1-analysis.json): 停止理由、host preflight table、token列、source code findings、TaskD findings。`device_use.formal_runs` は空、`not_measured` がtrue。
- `evidence/w83-20261225-host-preflight/`: 13本のhost JSON/ログ（default prompt A M2/M4、empty prompt、override-kv、invalid flags、ub160 assert）。
- 関連既存: [W8.1 session analysis](evidence/w81-20261224-session-analysis.json), [W8.2 mechanism report](03-iq3s-mechanism.md), [W4 incidents](../phase04-speed/evidence/w4-incidents.md)。
