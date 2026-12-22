#!/bin/bash
#SBATCH --account=ssm27-ic
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --job-name=limitation_pilot
#SBATCH --output=logs/%x-%j.out

# Phase 3 pilot of run/limitation_experiment.py, frozen bank snapshot (no learning), Qwen3-8B via local vLLM.
#   1. Screen 24 valid_seen candidates (4 per task type, mixed source counts): 'none' and 'ABC' x 8 repeats.
#   2. Keep 10 tasks whose pooled success is in [0.2, 0.8], spread over task types.
#   3. Run those 10 tasks x 10 conditions x R=16 (160 slots per task, batches of 40 slots of one game).
# Expected GPU time (estimate from the dry run's ~130 s per 40-slot batch): ~45 min screening + ~90 min pilot.
# Resumable: resubmitting with the same OUT_DIR skips finished screening and finished tasks.
# Usage: sbatch jobs/limitation_pilot.sh [snapshot_dir]   (default: newest exp_alfworld_memrl_bank_* snapshot)
# Config: memrl/configs/rl_alf_config.bank.yaml (the bank's own settings). Environment/vLLM/wait from jobs/smoke_test.sh.

CONFIG=configs/rl_alf_config.bank.yaml
SNAPSHOT_ARG=$1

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
# Bank snapshot (resolved before starting vLLM so a missing bank costs no GPU time)
if [ -n "$SNAPSHOT_ARG" ]; then
  SNAPSHOT=$SNAPSHOT_ARG
else
  SNAPSHOT=$(ls -d results/alfworld/exp_alfworld_memrl_bank_*/local_cache/snapshot 2>/dev/null | sort | tail -n 1)
fi
if [ -z "$SNAPSHOT" ] || [ ! -d "$SNAPSHOT" ]; then echo "ERROR: no bank snapshot found (got '$SNAPSHOT')"; exit 1; fi
echo "bank snapshot: $SNAPSHOT"
if [ ! -d "$HF_HOME/hub/models--gpt2" ]; then
  echo "ERROR: gpt2 tokenizer (used by MemOS sentence chunker) not in $HF_HOME; pre-download it on the login node"; exit 1
fi

# ---- start vLLM (as smoke_test.sh, plus two flags) ----
# --max-model-len 32768: MemRL prompts = few-shot examples + up to 5 retrieved memories + up to 30 steps
#   of history, and the config reserves max_tokens=4096 for the reply; 8192 would leave only ~4k for the prompt.
# enable_thinking=false: Qwen3 otherwise emits long <think> blocks that go into the ReAct history.
VLLM_LOG=../logs/vllm-$SLURM_JOB_ID.log
vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 32768 \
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

# ---- run the experiment; stop it if vLLM dies mid-run ----
OUT_DIR=${OUT_DIR:-results/limitation/pilot_$SLURM_JOB_ID}
RUN_LOG=../logs/limitation_pilot-run-$SLURM_JOB_ID.log
START=$(date +%s)
python run/limitation_experiment.py --config "$CONFIG" --snapshot "$SNAPSHOT" --out_dir "$OUT_DIR" \
  --name pilot --screen 24 --screen_repeats 8 --screen_band 0.2,0.8 --pilot_tasks 10 \
  --repeats 16 --max_parallel 40 --temperature 0.7 > "$RUN_LOG" 2>&1 &
PY_PID=$!
while kill -0 $PY_PID 2>/dev/null; do
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "ERROR: vLLM died during the run; stopping. Last lines of $VLLM_LOG:"
    tail -n 40 "$VLLM_LOG"; kill $PY_PID; exit 1
  fi
  sleep 30
done
wait $PY_PID
STATUS=$?
echo "Experiment finished in $(( ($(date +%s) - START) / 60 )) min with exit status $STATUS. Full log: $RUN_LOG"
grep -E "Loaded bank|Screening|\[screen |Selected|Running|\[task " "$RUN_LOG"
if [ $STATUS -ne 0 ]; then echo "ERROR: experiment failed:"; tail -n 40 "$RUN_LOG"; exit 1; fi

# ---- check the output ----
python - "$OUT_DIR/results.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ok = [r for r in rows if r["status"] == "ok"]
print(f"tasks written: {len(rows)}, ok: {len(ok)}, skipped: {len(rows) - len(ok)}")
bad = False
for r in ok:
    n_slots = len(r["slots"])
    print(f"task {r['task_index']} {r['task_type']}: slots={n_slots} missing={len(r['missing_slots'])} "
          f"q_unchanged={r['q_unchanged']} all_same_game={all(s.get('same_game') for s in r['slots'] if 'same_game' in s)} "
          f"elapsed={r['elapsed_s']}s")
    print("   q/sim:", [(m["label"], round(m["q_estimate"], 3), round(m["similarity"], 3)) for m in r["retrieval"]["selected"]])
    wrong_game = [s["slot"] for s in r["slots"] if s.get("same_game") is False]
    bad |= bool(r["missing_slots"]) or not r["q_unchanged"] or bool(wrong_game)
if len(ok) < 10 or bad:
    sys.exit("ERROR: pilot output failed checks (need 10 ok tasks, no missing slots, Q unchanged, right game)")
print("OK")
PY
