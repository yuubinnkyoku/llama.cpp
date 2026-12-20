# W3 evidence index

- `results/`: formal 22 W3 runs (66 files: json/log/metrics.txt), all executed under `gate.sh ... --min-mem 9`; 128-token 16 runs and 64-token 6 runs.
- `gate/`: W3 gate logs including failed waiting attempts (min-mem wait, no-run), final formal logs, and `w3-gate-status-after.log`.
- `build/`: host/Android build logs and sdot count.
- `host/`: host Q6_K math32 off regression and 128-token off/on math/chat/knowledge1 outputs and logs.
- `meta/`: W3 deploy manifest (12 files).
- `preliminary-manualwrapper-results/`: 22-run rerun that used the in-gate manual `MemAvailable>=9GiB` assert path (not built-in --min-mem); all output tokens identical to formal results. Kept for the deviation record.
- `w3-validation.json`: formal validation booleans and full hashes.
- `w3-summary.md`: formal hash/forward/time table.
- `w3-wrapper-vs-formal-token-equal.json`: preliminary-vs-formal output token equality map (22/22 true).
- `w3-host-acceptance-comparison.json`: host off/on prefix and W2 mismatch details.

Master report: `../08-early-stop.md`. Production preset: `../07-production-preset.md`.
