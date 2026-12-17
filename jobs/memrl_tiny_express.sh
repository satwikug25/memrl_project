#!/bin/bash
#SBATCH --account=ssm27-ic
#SBATCH --partition=ic-express
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.20gb:1   # 1/7 MIG slice of an H100, 20 GB
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=memrl_tiny_express
#SBATCH --output=logs/%x-%j.out

# Express plumbing test of the tiny MemRL run: same as memrl_tiny.sh, but on an ic-express H100 MIG
# slice (20 GB) with Qwen3-1.7B. 1 section over 5% of the train games (177 games), batch 8.
# Config: memrl/configs/rl_alf_config.express.yaml. Results from the 1.7B model are not used for the paper. Environment/vLLM/wait copied from jobs/smoke_test.sh.

CONFIG=configs/rl_alf_config.express.yaml

# ---- environment (same as smoke_test.sh) ----
export HF_HOME=/scratch/ssm27/hf_cache
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
if ! type module >/dev/null 2>&1; then
  source /usr/share/lmod/lmod/init/bash
fi
module load cuda/12.8
export CUDA_HOME=/sw/apps/cuda/12.8
echo "nvcc: $(which nvcc)"

cd /scratch/ssm27/memrl_project/memrl
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "git commit: $(git rev-parse --short HEAD)   config: $CONFIG"

# ---- pre-flight checks, before spending GPU time on vLLM startup ----
if [ -z "$OPENAI_API_KEY" ]; then echo "ERROR: OPENAI_API_KEY not set"; exit 1; fi
echo "OPENAI_API_KEY: set"
code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 15 https://api.openai.com/v1/models)
echo "api.openai.com HTTP status: $code (401 = reachable)"
if [ "$code" = "000" ]; then echo "ERROR: compute node cannot reach api.openai.com (embeddings need it)"; exit 1; fi
if [ ! -d "$HF_HOME/hub/models--gpt2" ]; then
  echo "ERROR: gpt2 tokenizer (used by MemOS sentence chunker) not in $HF_HOME; pre-download it on the login node"; exit 1
fi

if [ ! -d "$HF_HOME/hub/models--Qwen--Qwen3-1.7B" ]; then
  echo "ERROR: Qwen/Qwen3-1.7B is not in $HF_HOME; download it on the login node first"; exit 1
fi

# ---- start vLLM (as smoke_test.sh, plus three flags) ----
# --max-model-len 32768: MemRL prompts = few-shot examples + up to 5 retrieved memories + up to 30 steps
#   of history, and the config reserves max_tokens=4096 for the reply; 8192 would leave only ~4k for the prompt.
# enable_thinking=false: Qwen3 otherwise emits long <think> blocks that go into the ReAct history.
# --gpu-memory-utilization 0.85: leave headroom on the 20 GB MIG slice.
VLLM_LOG=../logs/vllm-$SLURM_JOB_ID.log
vllm serve Qwen/Qwen3-1.7B --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.85 \
  --default-chat-template-kwargs '{"enable_thinking": false}' > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID $PY_PID 2>/dev/null' EXIT

# ---- fail-fast wait: up to 15 min, exit at once if vLLM dies ----
for i in $(seq 1 90); do
  if curl -sf localhost:8000/v1/models > /dev/null; then break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "ERROR: vLLM exited during startup. Last lines of $VLLM_LOG:"; tail -n 40 "$VLLM_LOG"; exit 1
  fi
  sleep 10
done
if ! curl -sf localhost:8000/v1/models > /dev/null; then
  echo "ERROR: vLLM not ready after 15 min. Last lines of $VLLM_LOG:"; tail -n 40 "$VLLM_LOG"; exit 1
fi
echo "vLLM is up after ~$((i * 10)) s"

# ---- run MemRL; stop it if vLLM dies mid-run ----
RUN_LOG=../logs/memrl_tiny_express-run-$SLURM_JOB_ID.log
START=$(date +%s)
python run/run_alfworld.py --config "$CONFIG" > "$RUN_LOG" 2>&1 &
PY_PID=$!
while kill -0 $PY_PID 2>/dev/null; do
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "ERROR: vLLM died during the run; stopping MemRL. Last lines of $VLLM_LOG:"
    tail -n 40 "$VLLM_LOG"; kill $PY_PID; exit 1
  fi
  sleep 30
done
wait $PY_PID
echo "MemRL finished in $(( ($(date +%s) - START) / 60 )) min. Full log: $RUN_LOG"

# ---- summary (run_alfworld.py exits 0 even on errors, so check the log) ----
grep -E "Randomly sampling|Section 1: |Section 1 Training Stats|Cumulative Acc|Saved ckpt|Detailed results saved" "$RUN_LOG"
echo "mini-batches processed:  $(grep -c 'memory update complete' "$RUN_LOG")"
echo "Q-value update lines:    $(grep -c 'Updated Q-values' "$RUN_LOG")"
if grep -q "An unhandled error occurred" "$RUN_LOG"; then
  echo "ERROR: MemRL raised an unhandled error:"; grep -A 20 "An unhandled error occurred" "$RUN_LOG" | head -40; exit 1
fi
if ! grep -q "FULL EXPERIMENT FINISHED" "$RUN_LOG"; then
  echo "ERROR: run did not reach the final report"; tail -n 40 "$RUN_LOG"; exit 1
fi
echo "OK"
