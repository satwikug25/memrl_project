# Run log

GPU-hours = elapsed wall time × number of GPUs (from `sacct`).

| Job ID | Date | Script | Purpose | Config / resources | Runtime | GPU-h | Result |
|---|---|---|---|---|---|---|---|
| 12926145 | 2026-12-04 | `--wrap` (nvidia-smi) | Check A100 access | IllinoisComputes-GPU, 1×A100, 1 CPU | 00:00:13 | 0.004 | OK: A100 80GB visible |
| 12980435 | 2026-12-04 | `jobs/smoke_test.sh` (old version) | First vLLM smoke test | 1×A100, 4 CPU, 32G, 30 min | 00:30:13 | 0.50 | TIMEOUT. vLLM loaded Qwen3-8B, then FlashInfer JIT build of the sampling kernel failed (nvcc not found, ninja exit 127). Unbounded wait loop then ran to the time limit. |
| 13105243 | 2026-12-09 | `jobs/smoke_test.sh` (**old version**, as saved by Slurm at submit) | Intended as the fixed smoke test | 1×A100, 4 CPU, 32G, 30 min | never started | 0 | CANCELLED while pending: the saved script was the unfixed version. |
| 13105795 | 2026-12-09 | `jobs/smoke_test.sh` (fixed, commit a902d0a) | Check vLLM starts with the fixes; check compute-node internet | 1×A100, 4 CPU, 32G, 30 min | 00:03:03 | 0.05 | OK: COMPLETED 0:0 on ccc0389. vLLM up in ~180 s (max-model-len 8192), chat request answered, api.openai.com returned HTTP 401 (reachable) |
