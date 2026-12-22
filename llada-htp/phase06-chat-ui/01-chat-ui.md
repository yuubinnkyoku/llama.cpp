# W6: iLLaDA-8B through the Box normal AI Chat UI

- Date: 2026-12-22
- Box branch: `codex/llada-w6`, base `89842e6`, commit **`d920973`**
- llama.cpp base: `ba5403d6b` (W5.1). Only this report and `phase06-chat-ui/evidence/`
  are added on the llama.cpp branch; no llama.cpp source or probe changes.
- APK: 215,596,627 bytes, SHA256
  `e47a2e10a652e8983e1b14f87023b18ac79a8e58875dab8f22775e7721310102`,
  versionCode 55, versionName 1.0.13, package `com.box.gallery.qwen4`.
- Result: **normal AI Chat UI passes 3/3 single-turn W4.1-on token-hash anchors.**
  The two-turn UI sample runs and its turn-2 input equals
  `tokenizer.apply_chat_template(...)` exactly. W6 does not make a multi-turn
  quality judgment. The W5 `LladaActivity` math regression also passes.

## 1. Implementation (Box only)

New files:

- `engine/LladaChatEngine.kt`: W5-probe-backed chat engine. It reuses the shared
  `LladaRunner` for process start, `GGML_HEXAGON_LIBHTP_DIR`, `LD_PRELOAD`,
  skel/model preparation, memory guard, JSON result reading, mirroring and stop.
  The probe binary and its arguments are unchanged from W5. `loadModel` only
  accepts the W5 internal model path. It exposes `loadModel`, `generateResponse`,
  `stopGeneration` and `resetConversation` equivalents to the existing engine.
- `runtime/LladaChatModelHelper.kt`: an `LlmModelHelper` that owns one
  `LladaChatEngine` per selected model and handles initialize, reset, cleanup and
  stop. It is additive; it does not share the smollm `LlamaCppEngine` map.

Changed files:

- `engine/InferenceEngineType.kt`: adds `LLADA_DIFFUSION`. A GGUF basename
  containing `illada` (case-insensitive) is detected before the generic `.gguf`
  case. `LITE_RT` and `LLAMA_CPP` detection are otherwise unchanged.
- `runtime/ModelHelperExt.kt`: returns the new helper only for the new enum
  value; existing LiteRT, llama.cpp and AICore routes are unchanged.
- `ui/llmchat/LlmChatViewModel.kt`: after the normal initialization wait, an
  iLLaDA engine branch builds the prompt from the visible chat text messages and
  calls `LladaChatEngine.generateResponse`. It also reads the new engine's
  tokens/s value for the existing stats line. The other engines still use
  `runtimeHelper.runInference` exactly as before.
- `assets/model_allowlist.json`: adds `iLLaDA-8B-Instruct-IQ4_XS` as an
  `llm_chat` model. Its `localModelFilePathOverride` is the existing W5 internal
  file:
  `/data/user/0/com.box.gallery.qwen4/files/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf`.
  It is marked Downloaded because that file exists; no download is performed.
  Minimal/max context values are 8 GB device memory, 128 max tokens, 192 context,
  temperature 0, and the NPU accelerator. The engine ignores UI sampling knobs;
  the following fixed W4.1 production settings are the actual generation args.
- `app/build.gradle.kts`: versionCode 54 -> 55, versionName 1.0.12 -> 1.0.13.

Fixed generation configuration (same in every W6 generation):

- IQ4_XS model, `s32` (block32, steps160), `ngl33`, `c192`, `b160`, `ub160`,
  `algorithm4`, greedy, temp 0, seed 1234, `--diffusion-early-stop`.
- Stage B / `--diffusion-step-early-stop` is **not** passed (W5.1 rejected it).
- The probe is `libllada_token_probe.so` SHA256
  `00151e7b88c1696e296f2dacb2f1123984942fe13532dcf1f600a52c4a7e5229`,
  exactly the W5 binary. No edits to it, to `LladaRunner`, or to the W5 screen.

### Model-selection path checked

UI automation observed: Home `AI Chat task with 7 models` -> model list contains
`iLLaDA-8B-Instruct-IQ4_XS` with "Downloaded" and 4.3 GB -> expand -> Open ->
normal AI Chat screen. The chat header shows the current model is
`iLLaDA-8B-Instruct-IQ4_XS`. The UI dumps for this path are
`w6-20261222-results/w6_ui_flow_models.xml`, `w6_ui_flow_expanded*.xml`, and
`w6_ui_flow_chat.xml`. The "Open" click landed on the normal `LlmChatScreen`
(the same screen used by Qwen4), not on `LladaActivity`.

## 2. Chat template and message construction

Reference used: the local iLLaDA HF `chat_template.jinja` and the official
LLaDA repository `chat.py` (`apply_chat_template(messages,
add_generation_prompt=True)`). Its rendered form is:

```
<[BOS]>user
<user content><[EOS]><[BOS]>assistant
```

with the same `BOS role newline content EOS` block for each earlier turn and a
final `<[BOS]>assistant\n` generation prefix.

The diffusion CLI has `common_params.enable_chat_template = true` (its default),
and `format_input_text` applies the model chat template to `-p` as one user
message. Therefore:

- **Single-turn**: `LladaChatEngine.buildPrompt` returns the user text unchanged.
  The CLI then produces the exact W4.1/W5 prompt: for `math`, 32 tokens,
  `<[BOS]>user\n...<[EOS]><[BOS]>assistant\n>`.
- **Multi-turn**: without changing the CLI/probe, `buildPrompt` puts the
  template's inter-turn boundaries directly into that one user content. Starting
  from the first user text, for every later turn it appends
  `<[EOS]><[BOS]>{role}\n{trim(content)}`. The CLI adds the outer
  `<[BOS]>user\n` prefix and the final `<[EOS]><[BOS]>assistant\n`. The resulting
  string is byte-identical to
  `tokenizer.apply_chat_template(messages, add_generation_prompt=True,
  tokenize=False)`; I verified both the string and token IDs for the two-turn
  sample via Python. The actual turn-2 UI run has `n_input=122`, exactly the
  Python template token count (not merely a similar length).
- Roles are derived from visible `ChatMessageText.side`: `ChatSide.USER` ->
  `user`, `ChatSide.AGENT` -> `assistant`.
- iLLaDA's template has no system role (the reference template raises for it).
  W6 therefore does not include the separate system prompt field; this is a
  limitation for W6.1.
- No context truncation/window policy is implemented. The existing fixed
  `ub160` is retained: at 2 turns the input is 122 tokens, leaving 38 tokens for
  the answer. After two exchanges the UI context indicator showed 128/128. A
  longer conversation will need a policy in W6.1 or a separate design.
- The template changes token accounting; only the single-turn 3 hash anchors are
  compared with W4.1. The multi-turn hash/token is **not** treated as an anchor.

## 3. Hash regression through the normal chat UI

All three sends were made by typing into the normal chat EditText, pressing its
send button, and reading the app result mirror. Each run first reset the chat so
the prompt was a fresh single-turn (n_input=32). The Python comparison
`validate_w6_results.py` checks the full input-token array, full output-token
array, token hash, forward count and n_input against the W4.1 on result JSON.

| prompt | chat UI token hash | W4.1-on reference | exact tokens/input match | n_forward | n_output | first EOS |
| --- | --- | --- | --- | ---: | ---: | ---: |
| math | `dbb36f69729a100d5b423803a6d5b21fb5b2ba29887f937962f42604153e2c1a` | same | 3/3 exact (input and output arrays) | 96 | 67 | 66 |
| chat | `9fc36896fabf3928ab3c25554d60e2531f278d5058181091a76514639dabce4c` | same | same | 96 | 91 | 90 |
| knowledge1 | `68f6ac0ac10ca01bd8f380ac3d490c2cef805744bcf3306dd1554d4f9c6a940f` | same | same | 64 | 58 | 57 |

**Normal-chat hash result: 3/3 PASS.** The UI itself showed the response text
and context; the hash is read from the app's own `last_result_summary.txt`
written by `LladaRunner.mirror()` after the run. No post-hoc hash alteration.

W5 screen regression: `LladaActivity` + `LladaService` with `promptId=math` and
autostart still gives the same math hash, n_forward=96, n_output=67, first
EOS=66. It was checked after the final APK rebuild (see
`w6-20261222-results/w6_llada_activity_math_*` and the validation JSON).

## 4. Progress and completion behavior

- While running, the existing `ChatMessageLoading.extraProgressLabel` displays
  strings such as `diffusion step 2/160` and `diffusion step 11/160`; these were
  captured mid-run by UI dumps `w6_ui_<name>_progress_mid.xml`.
- Progress comes from polling `LladaRunner.lastProgress()` every 200 ms and
  replacing the loading message label. No token stream or block partial text is
  emitted; the response text arrives in one piece when the probe completes.
- On success the engine calls `resultListener(response, false, null)` then
  `resultListener("", true, null)`; finishing updates the existing message stats
  and persistence. On error it reports through the existing error path; stop
  calls `LladaRunner.stop()` and cancels the job.
- The engine only calls completion when the child exited 0 and `last_result.json`
  can be read. The memory guard is the unchanged `LladaRunner` 7 GiB check.

### Reference speed (not a quality target)

`internal` is the probe log `total time`; `wall` is the host stopwatch from send
tap to summary appearance and includes the W6 UI automation's fixed 2 s sleep and
a uiautomator progress dump, so it is only a reference. `TTFT` is the value
displayed by the chat UI for the completed single chunk. Do not compare these
absolute numbers with another session; W6 did not set a 25 s target.

| run | n_forward | internal ms | host wall ms (automation overhead included) | UI TTFT s |
| --- | ---: | ---: | ---: | ---: |
| single math | 96 | 12,189.25 | 18,925 | 17.8 |
| single chat | 96 | 13,095.77 | 21,345 | 20.5 |
| single knowledge1 | 64 | 8,468.78 | 17,256 | 15.9 |
| two-turn sample turn 1 | 64 | 8,427.83 | 17,471 | 15.9 |
| two-turn sample turn 2 | 42 | 5,580.70 | 14,195 | 12.7 |
| LladaActivity math regression | 96 | 13,250.35 | not measured | not measured |

## 5. Two-turn sample (functional only)

The sample is knowledge1 -> math. Turn 1's output is the same W4.1-on
knowledge1 text; turn 2 appended that assistant text and the new user question
using the template above. Its input token array is exactly the Python
`apply_chat_template` result for those three messages (122 tokens).

- User 1: `What is the capital of France? Answer with only the city name. The final answer should be short and clear please.`
- Assistant 1 (decoded output, including its thinking text): see
  `w6-20261222-multiturn-sample.md`.
- User 2: `What is 17 + 25? Answer with only the number. The answer should be short and clear.`
- Assistant 2: `/think`-prefixed text beginning
  `Got it, let's see. The question is asking for 17 + 25. First, I need to do the addition. 17 plus `
  (last token is 38 of this turn). It stops because the fixed ub160 window left
  only 38 output tokens; it is not a collapsed repetition.
- `turn2` hash `2017daae1b3138737038ed51d7976a831dfdeae75f8b94b50734e30da0236838`,
  n_forward=42, first EOS=-1, early_stopped=false. This is a functional sample,
  not a quality-gate pass for multi-turn (W6.1 owns the quality design).

## 6. Gate, safety, sdot

- Every device operation used `gate with --project llada --min-mem 7`; accepted
  driver logs include `[gate] MemAvailable=... >= 7GB OK` and waited for a lock
  without `--timeout`. The full explicit `gate status` snapshots are in
  `evidence/w6-20261222-gate-status.txt`; key excerpt:
  - final cleanup gate 19:06:38: `lock: HELD project=llada pid=1035`,
    `token: llada pid=1035 at=2026-12-22 19:06:35`,
    `mem: MemAvailable=10 GB (10609720 kB)`.
  - after release 19:15:07: `lock: free`, `token: (none)`,
    `mem: MemAvailable=7 GB (8055268 kB)`.
- Actual transport: `100.108.106.81:5555` (Tailscale); board `ro.serialno`
  `324753221196`; device NX741J. The known 192.168.55.12 was unreachable (as in
  W5.1), no direct adb was used in W6.
- sdot guard: **1,120** (same libggml-cpu.so SHA256 `84a767b6...`; evidence file
  `w6-20261222-sdot.txt`).
- Screen original at W6 start: `screen_off_timeout=30000`,
  `stay_on_while_plugged_in=0`; after all accepted tests it was restored to those
  values and Dozing (cleanup gate 19:06). The temporary IME switch was restored:
  original `com.kazumaproject.markdownhelperkeyboard.npu/...IMEService` active,
  Gboard disabled again; final gate status free at 19:15.
- No token clear was run. No GATE_LOST / GATE_TIMEOUT is present in the W6 logs.
  No native model, probe, ggml, hexagon or preset file was changed.

## 7. Deviations and incident report

1. **Double chat template found and fixed before acceptance.** The diffusion CLI
   applies the model chat template by default to `-p`. My first builder also
   embedded the template, so the first math run had n_input=39 and hash
   `344c1e...` (not the anchor). I removed the extra outer template and made the
   builder produce only the inter-turn content that the CLI's template completes.
   All accepted runs in sections 3-5 are from the final APK after this fix. The
   failed logs are kept (`w6_20261222_1835_send-math.log`, etc.).
2. **IME workaround.** The device's normal IME is the Japanese
   Kazumaproject NPU IME, which turned `input text` ASCII into kana. I temporarily
   enabled and selected Gboard for test typing, then restored the original IME
   and disabled Gboard again. This is a test-harness setting change only, no app
   data change. One initial attempt with the wrong keyboard and one leftover
   kana were cleared by DEL before sending; no wrong prompt was submitted.
3. **Owner foreground use.** Between gate calls the owner (or another UI user)
   moved the phone through Waterfox, Twitter/X and Grok; one pre-guard type
   helper sent a tap and prompt text to Waterfox before I noticed, and Box was
   not in front. I added foreground-focus and IME guards to the driver and used
   `am start` inside the gate to return Box to the front. I did not stop the
   browser or clear its tabs; the browser-side text (if saved by that page) is an
   unintended side effect. All accepted runs were made only after the guard
   confirmed `com.box.gallery.qwen4`/MainActivity was the focused window. A later
   extra gate-status retry was blocked by these foreground apps and is not
   reported as an accepted measurement.
4. **ZTE touch-disabled mode.** Waking the screen once produced
   `com.zte.zgesture` "タッチ無効化モード". I cleared it with the documented
   volume-up + power key sequence through the gate, then brought Box to the
   front. No app/state was lost. This is also why later wake cycles used the
   guarded `am start` path.
5. **Transient packaging retry.** `:app:assembleRelease` again hit the
   Phase82-style `packageRelease IncrementalSplitterRunnable` failure; an
   immediate retry succeeded. `android.newDsl` was toggled false only for builds
   and restored true (never committed). The final APK was built after removing
   the temporary prompt-debug trace code.
6. **Recording gaps.** The accepted driver gate runs carried the gate
   `MemAvailable` line but not a full `gate status` snapshot. I tried to redo one
   math run with an explicit status wrapper; device foreground changed to the
   owner apps, so it failed before generation and is not accepted. The explicit
   status snapshots attached here are from the same final cleanup gate and
   post-release state. The W6 logs do contain no token orphan and no gate loss.

## 8. Owner note and what W6 did not do

- Owner note (to carry forward): daily owner use is free, but **do not start or
  generate with the app while another project holds the gate lock during a
  measurement** (that pollutes measurements). The app uses the NPU and more than
  4.3 GB of memory.
- W6 did not: change the probe, llama.cpp, ggml or hexagon backend; re-run a
  quality gate; change generation flags (including Stage B); implement partial
  block streaming; persist a resident probe; implement a multi-turn quality
  gate; or change `07-production-preset.md`.
- Evidence index: `w6-20261222-validation.json` (all checks and metric tables),
  `w6-20261222-multiturn-sample.md`, `w6-20261222-gate-status.txt`,
  `w6-20261222-sdot.txt`, `w6-20261222-facts.json`, plus the unique-dated
  `w6-20261222-logs/` (66 files) and `w6-20261222-results/` (58 files).
