# Run log

GPU-hours = elapsed wall time × number of GPUs (from `sacct`).

| Job ID | Date | Script | Purpose | Config / resources | Runtime | GPU-h | Result |
|---|---|---|---|---|---|---|---|
| 12926145 | 2026-12-04 | `--wrap` (nvidia-smi) | Check A100 access | IllinoisComputes-GPU, 1×A100, 1 CPU | 00:00:13 | 0.004 | OK: A100 80GB visible |
| 12980435 | 2026-12-04 | `jobs/smoke_test.sh` (old version) | First vLLM smoke test | 1×A100, 4 CPU, 32G, 30 min | 00:30:13 | 0.50 | TIMEOUT. vLLM loaded Qwen3-8B, then FlashInfer JIT build of the sampling kernel failed (nvcc not found, ninja exit 127). Unbounded wait loop then ran to the time limit. |
| 13105243 | 2026-12-09 | `jobs/smoke_test.sh` (**old version**, as saved by Slurm at submit) | Intended as the fixed smoke test | 1×A100, 4 CPU, 32G, 30 min | never started | 0 | CANCELLED while pending: the saved script was the unfixed version. |
| 13105795 | 2026-12-09 | `jobs/smoke_test.sh` (fixed, commit a902d0a) | Check vLLM starts with the fixes; check compute-node internet | 1×A100, 4 CPU, 32G, 30 min | 00:03:03 | 0.05 | OK: COMPLETED 0:0 on ccc0389. vLLM up in ~180 s (max-model-len 8192), chat request answered, api.openai.com returned HTTP 401 (reachable) |
| 13282269 | 2026-12-17 | `jobs/memrl_tiny.sh` (commit 2247e2d) | First tiny MemRL run: prove episodes run, memories are added, Q-values update | `rl_alf_config.tiny.yaml`: Qwen3-8B (thinking off), dataset_ratio 0.05, 1 section, batch 8, mode test; 1×A100, 4 CPU, 32G, 1:30 | 00:33:13 | 0.55 | FAILED (exit 1) after training finished. Waited 3.3 h in queue. 177 games, 23 mini-batches, 23 memory updates, 23 Q-value updates, training success 43.50% (avg steps 21.24), snapshot 1 saved (177 memories). Crash in final report: KeyError 'after_section' (MemRL report assumes eval rows exist; mode test has none). Results CSV not written. |
