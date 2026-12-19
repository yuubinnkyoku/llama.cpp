# W2 evidence index

- `results/`: all valid W2 raw result triplets (json/log/metrics.txt), 219 files. Includes 64-token Q4_0/Q6_K HTP 48 runs, Q6_K CPU 8 runs, 128-token 16 runs, q6_math32_check.
- `host-bf16/`: 8 host BF16 steps/block32 64-token references with json/log and progress.
- `gate/`: all W2 gate logs; every run log includes the status check 1 s after lock acquisition. `w2-gate-status-after.log` is the final free status.
- `logs/`: quality eval JSON, manual labels, table, Q6 facts, quantize logs, manifest, q6 host math32 reference.
- `w2-quality-summary.json`: 81 run combined summary (manual + mechanical values + text + time + swap).
- `w2-quality-table.md`: compact 48-run 64-token grid plus 128/cpu tables.
- `invalid-dozing/`: Q6_K HTP check + 64-token matrix + first CPU run performed while screen Dozing, all invalid; kept for transparency.
- `invalid-q6-cpu-math-swap1/`, `invalid-q6-cpu-math-swap2/`: Q6_K CPU math retries with peak VmSwap 1.94 GiB and 3.54 GiB; invalid.
- W2 master report: `../06-quality-gate.md`; termination design: `../05-termination-spec.md`.
