#!/bin/bash
#SBATCH --account=ssm27-ic
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --job-name=compare_memory
#SBATCH --output=logs/%x-%j.out

# Comparison for the limitation study: no memory vs. normal MemRL retrieval, frozen bank (no learning),
# Qwen3-8B via local vLLM, same temperature as the pilot (0.7).
#   Each game of each split is played REPEATS times per condition, batches of up to 35 different games.
# Default: valid_seen (140 games) x 2 conditions x R=4 = 1,120 episodes.
#   Expected GPU time (estimate from the pilot's ~2.3 s/episode and the bank's ~5.2 s/episode): ~0.8-1.3 h.
# Resumable: resubmitting with the same OUT_DIR skips finished batches.
# Usage: [SPLITS=valid_seen,valid_unseen] [REPEATS=4] sbatch jobs/compare_memory.sh [snapshot_dir]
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

# ---- run the comparison; stop it if vLLM dies mid-run ----
SPLITS=${SPLITS:-valid_seen}
REPEATS=${REPEATS:-4}
OUT_DIR=${OUT_DIR:-results/compare/compare_$SLURM_JOB_ID}
RUN_LOG=../logs/compare_memory-run-$SLURM_JOB_ID.log
echo "splits: $SPLITS  repeats: $REPEATS  out: $OUT_DIR"
START=$(date +%s)
python run/compare_memory.py --config "$CONFIG" --snapshot "$SNAPSHOT" --out_dir "$OUT_DIR" \
  --name compare --splits "$SPLITS" --repeats "$REPEATS" --batch_size 35 --temperature 0.7 > "$RUN_LOG" 2>&1 &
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
echo "Comparison finished in $(( ($(date +%s) - START) / 60 )) min with exit status $STATUS. Full log: $RUN_LOG"
grep -E "Loaded bank|Plan:|\[batch " "$RUN_LOG"
if [ $STATUS -ne 0 ]; then echo "ERROR: comparison failed:"; tail -n 40 "$RUN_LOG"; exit 1; fi

# ---- check the output ----
python - "$OUT_DIR/summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
c = s.pop("_checks")
print("checks:", c)
for split, r in s.items():
    print(f"{split}: none {r['none']['successes']}/{r['none']['episodes']}  memrl {r['memrl']['successes']}/{r['memrl']['episodes']}")
    if "paired" in r:
        p = r["paired"]
        print(f"   paired over {p['games']} games: memrl - none = {p['mean_diff_memrl_minus_none']:+.3f} "
              f"95% CI {p['ci95_over_games']}, better/worse/tied {p['games_memrl_better']}/{p['games_memrl_worse']}/{p['games_tied']}, "
              f"sign test p={p['sign_test_p']:.4g}")
    print("   memrl retrieval:", r["memrl_retrieved"])
if c["memrl_ids_same_across_repeats"] is not None and c["memrl_ids_same_across_repeats"] < 1:
    print("WARNING: some games got different memories in different repeats (expected identical; check embeddings)")
if c["batches_written"] < c["batches_planned"] or c["missing_games"] or c["unexpected_gamefiles"] or not c["q_unchanged"]:
    sys.exit("ERROR: comparison output failed checks (all batches written, no missing/unexpected games, Q unchanged)")
print("OK")
PY
