#!/bin/bash
#SBATCH --account=ssm27-ic
#SBATCH --partition=ic-express
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.20gb:1   # 1/7 MIG slice of an H100, 20 GB
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=smoke_express
#SBATCH --output=logs/%x-%j.out

# Express smoke test: same as smoke_test.sh, but on an ic-express H100 MIG slice (20 GB) with Qwen3-1.7B.
# Plumbing check only; results from the 1.7B model are not used for the paper.

# ---- environment ----
export HF_HOME=/scratch/ssm27/hf_cache        # model is already downloaded here
export HF_HUB_OFFLINE=1                       # never try to download on a compute node
export VLLM_USE_FLASHINFER_SAMPLER=0          # FlashInfer sampler JIT-compiles kernels and needs nvcc

# Batch jobs may not have the module system initialized.
if ! type module >/dev/null 2>&1; then
  source /usr/share/lmod/lmod/init/bash
fi
module load cuda/12.8
export CUDA_HOME=/sw/apps/cuda/12.8           # the cuda/12.8 module sets PATH but not CUDA_HOME
echo "nvcc: $(which nvcc)"

cd /scratch/ssm27/memrl_project/memrl
source .venv/bin/activate
nvidia-smi

if [ ! -d "$HF_HOME/hub/models--Qwen--Qwen3-1.7B" ]; then
  echo "ERROR: Qwen/Qwen3-1.7B is not in $HF_HOME; download it on the login node first"; exit 1
fi

# ---- start vLLM ----
VLLM_LOG=../logs/vllm-$SLURM_JOB_ID.log
vllm serve Qwen/Qwen3-1.7B --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.85 > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

# ---- fail-fast wait: up to 15 min, exit at once if vLLM dies ----
for i in $(seq 1 90); do
  if curl -sf localhost:8000/v1/models > /dev/null; then break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "ERROR: vLLM exited during startup. Last lines of $VLLM_LOG:"
    tail -n 40 "$VLLM_LOG"
    exit 1
  fi
  sleep 10
done
if ! curl -sf localhost:8000/v1/models > /dev/null; then
  echo "ERROR: vLLM not ready after 15 min. Last lines of $VLLM_LOG:"
  tail -n 40 "$VLLM_LOG"
  exit 1
fi
echo "vLLM is up after ~$((i * 10)) s"

# ---- one request ----
curl -s localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-1.7B","messages":[{"role":"user","content":"Say hello"}],"max_tokens":20}'
echo

# ---- internet check (no key sent; HTTP 401 means reachable) ----
code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 15 https://api.openai.com/v1/models)
echo "api.openai.com HTTP status from compute node: $code (401 = reachable, 000 = no connection)"
