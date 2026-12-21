# W4 operational incidents and deviations (self-report)

1. **First Task A attempt stopped at 83/120 runs.** The original one-gate Q6_K sweep was run
   2026-12-20 13:35 onward. `w4_step_s32_r3_math2` returned rc255 with
   `adb: error: failed to get feature set: device offline` (repeated); gate released 14:33:46 and
   27b acquired 14:33:50. The 83 completed runs had 249 result files: rep1 and rep2 for all 5
   s points, plus s32 rep3 math/code/chat. They are preserved in `pre-outage-results/`. No device
   operation was done until the owner reported reconnect. The original failed-attempt gate log
   path was later reused for the successful fresh sweep, so its full original text was
   **overwritten**. The count, failing tag, rc and timestamps were observed at the time and are
   recorded here and in `pre-outage-results/`.

2. **Gate token race after reconnect.** At 22:38:46 gate status was lock=free with an orphan
   token `llada pid=5 at=2026-12-20 13:35:29` and 3 GB memory. Vibe allowed a token clear. Before
   the clear, 27b acquired the gate at 22:38:59. My `token clear` at 22:39:41 removed that
   active project's token, leaving `lock=HELD project=27b` with `token: (none)`. I reported this
   immediately. Vibe said to wait for 27b; 27b released at 23:06:06. I did not touch the device
   while 27b held it. The final status was consistent after the later wake.
   The audit also records `FORCE_RELEASE pid=2550 victim_project=27b` at 23:12:36 and my next
   `llada` acquire at 23:12:40. I did not invoke `gate release --yes` and no W4 script calls it;
   I did not observe the FORCE_RELEASE line at the time. After 27b acquired again at 23:06:22 I
   was waiting in `gate with`; the audit shows this acquired at 23:12:40 after the force release.
   The actor and reason for that FORCE_RELEASE are not known from my session. This needs
   review as an unexplained gate event.

3. **After the first offline, screen was left in the W4 awake state for the pause.** The
   recorded original remained `screen_off_timeout=30000` and `stay_on_while_plugged_in=0`;
   W4 had set `14400000`/`15`. I reasserted awake only with the stored original untouched via
   `15-w4-resume-wake.sh`. After all measurements I ran W3's `51-w3-restore-screen.sh`:
   before `14400000`/`15`, after `30000`/`0`. The transcript is in
   `gate/w4-gate-restore-screen.log`; gate was free at the final `status` (15:22:25).

4. **Second adb failure during C2.** IQ4_XS C2 completed (24 runs). While pushing Q4_K_M the
   gate exited1 at 04:08:38 with
   `adb: failed to copy ... no response: Broken pipe`; gate released and 27b acquired at
   04:08:41. The command was not retried during the pause. After that I asked Vibe instead of
   continuing; Vibe instructed me to proceed autonomously. At 14:22 gate was free,
   MemAvailable 8.31 GB. A gate-held cleanup (`58-w3-memgate-run.sh`) plus
   `15-w4-resume-wake.sh` succeeded at 14:23. Q4_K_M push and C2 completed 15:21:19.
   Therefore IQ4_XS C2 and Q4_K_M C2 are not from one gate session; C1 and all Task A points
   are from their respective single sessions. Speed ranking is taken from C1.

5. **`--min-mem 9` was not lowered for any formal measurement.** After the outages the gate was
   briefly at 8.31 GB. I used the existing cleanup wrapper and then started formal work with
   `--min-mem 9` (observed 9.8-10.3 GB). The 03free/cleanup calls themselves were setup calls,
   not measurement runs.

6. **No GATE_LOST (74) or GATE_TIMEOUT (75) exit was seen** in the W4 gate logs. Runs with
   nonzero exit are the first offline interruption and the Q4_K_M push Broken pipe above.

7. **Device state at close.** The Q4_K_M candidate is the last model left on the device by the
   C2 script; the production Q6_K file was not reinstalled after C2. No `07-production-preset.md`
   change was made. The model file present is Q4_K_M, not a declaration that it is adopted.

8. **Controls.** All Task A/B/C runs had early-stop off. All Task A values use greedy
   algorithm4. B2 ran algorithms0-3 without greedy because the CLI rejects
   `--diffusion-greedy` for algorithms other than4. All measurements used the serial
   `192.168.55.12:5555` under project llada. sdot count after the B1 source change is still 1120
   and the post-change default-off host math32 output hash is the W2 8a24eb62... hash.
