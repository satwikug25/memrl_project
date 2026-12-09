# Project: MemRL reproduction and memory-interaction experiment

## Who and why
I'm a master's student (UIUC, Prof. Klara Nahrstedt's group; advisor Ragini Gupta) researching experience memory for LLM agents. I must be able to explain every change, so explain what you did and why after each step.

## Layout
- `memrl/` — MemRL's code (https://github.com/MemTensor/MemRL, commit c1b322c), with my changes on top.
- `jobs/` — Slurm job scripts. `jobs/smoke_test.sh` is the working template.
- `remote.sh` — helper for running on the cluster.
- `results/` — results copied back from the cluster (not in git unless I say so).

## How code runs
- I edit code on my Mac (macOS, no NVIDIA GPU). ALFWorld + vLLM can't run here; all real runs happen on the cluster.
- Cluster: Illinois Campus Cluster. Repo is cloned at `/scratch/ssm27/memrl_project`. SSH host alias: `icc` (connection sharing is set up; I log in once per session).
- Python env on the cluster: `/scratch/ssm27/memrl_project/memrl/.venv` (Python 3.10, installed with `uv pip`). Activate it and use plain `python`. Do NOT use `uv run` inside `memrl/` — it re-resolves MemRL's pyproject and fails.
- Commands:
  - `./remote.sh submit jobs/<script>.sh` — git push, git pull on the cluster, sbatch
  - `./remote.sh status` — squeue
  - `./remote.sh log <jobid>` — tail the job log
  - `./remote.sh cancel <jobid>`
  - `./remote.sh fetch` — rsync results back to my Mac
- Never run heavy work over plain ssh (that runs on the login node). Always use sbatch scripts in `jobs/`.

## Cluster resources
- Slurm account: `ssm27-ic`.
- `IllinoisComputes-GPU`: A100 80GB (`--gres=gpu:A100:1`) or H200 (`--gres=gpu:H200:1`). Use one A100 unless there's a reason not to.
- `ic-express`: short interactive/test jobs (H100).
- Budget: 1,000 GPU-hours total for the year. Keep test jobs short, request one GPU, and report GPU-hours used after every job.
- Storage: large files go in `/scratch/ssm27` (purged after 30 days unused). Results worth keeping must be fetched and committed.
- Models: Qwen/Qwen3-8B is downloaded to `$HF_HOME=/scratch/ssm27/hf_cache`. Agent LLM is served with vLLM inside the job (see `jobs/smoke_test.sh`).
- Embeddings: OpenAI `text-embedding-3-large` (MemRL's similarity thresholds are calibrated on it). `OPENAI_API_KEY` is set in `~/.bashrc` on the cluster. Never write keys into any file in this repo.

## Lessons learned / required in every GPU job script
Every GPU job script starts from `jobs/smoke_test.sh`. Copy its header, environment block, vLLM start and wait loop; change only what the job needs.
- **Slurm header:** `--account=ssm27-ic`, `--cpus-per-task=4`, `--mem=32G`, one GPU. Partition and GPU type must match: `--partition=IllinoisComputes-GPU` with `--gres=gpu:A100:1` (or `H200:1`). Don't request a GPU type the partition doesn't have. `--output=logs/%x-%j.out`.
- **Environment variables:**
  - `HF_HOME=/scratch/ssm27/hf_cache` (models are cached there)
  - `HF_HUB_OFFLINE=1` (never download from a compute node; anything needed must be pre-cached from the login node)
  - `VLLM_USE_FLASHINFER_SAMPLER=0` (the FlashInfer sampler JIT-compiles kernels and needs nvcc; that crashed the first smoke test, job 12980435)
- **CUDA module:** `module load cuda/12.8` and `export CUDA_HOME=/sw/apps/cuda/12.8`. The module sets PATH but not CUDA_HOME, and `/usr/local/cuda` doesn't exist on compute nodes. Batch jobs may not have `module` defined, so first run `type module >/dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash`.
- **Fail-fast wait loop:** start vLLM in the background, save its PID, and `trap` a kill on exit. Poll `/v1/models` every 10 s for at most 15 min. If the vLLM process dies, print the tail of its log and `exit 1` at once. Never use an unbounded `until curl ...` loop: when vLLM crashed, that loop burned the whole time limit.
- **vLLM:** `vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len <N>`, log to `../logs/vllm-$SLURM_JOB_ID.log`.
- **Exit codes:** `run/run_alfworld.py` catches all exceptions and exits 0. Job scripts must grep its log for errors and set the exit status themselves.
- **Secrets:** `OPENAI_API_KEY` comes from the environment (`~/.bashrc`, passed on by sbatch). Configs use `"${OPENAI_API_KEY}"`. Scripts may print only whether it is set, never its value.

## Rules
- Do not modify or delete existing experiment outputs. Write new outputs to new folders.
- Never invent or estimate results. Report only what actually ran: exact command, config, number of episodes, GPU-hours.
- Keep MemRL's original behavior unchanged; any experiment hook must be a no-op by default. Don't edit MemRL's `pyproject.toml`.
- Copy configs rather than editing originals (e.g. `configs/rl_alf_config.local.yaml`).
- Ask me before any job longer than ~1 hour of GPU time, or anything costing API money beyond embeddings.
- Keep `RUNLOG.md` updated: every job submitted, its purpose, config, job ID, runtime, GPU-hours and result.
- Work in phases and stop at each checkpoint for my approval.