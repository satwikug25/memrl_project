#!/bin/bash
#SBATCH --account=ssm27-ic
#SBATCH --partition=cpu-interactive
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=survey_bank
#SBATCH --output=logs/%x-%j.out

# CPU-only (no GPU, no vLLM, no LLM calls): run/survey_bank.py lists what MemRL would retrieve for each
# valid_seen task from a frozen bank snapshot. Cost: OpenAI embeddings for 140 task descriptions (+ any bank
# keys whose embeddings are not cached), i.e. cents.
# Usage: sbatch jobs/survey_bank.sh [snapshot_dir]   (default: newest exp_alfworld_memrl_bank_* snapshot)

CONFIG=configs/rl_alf_config.bank.yaml
SNAPSHOT_ARG=$1

export HF_HOME=/scratch/ssm27/hf_cache
export HF_HUB_OFFLINE=1

cd /scratch/ssm27/memrl_project/memrl
source .venv/bin/activate
echo "git commit: $(git rev-parse --short HEAD)   config: $CONFIG   node: $(hostname)"

if [ -z "$OPENAI_API_KEY" ]; then echo "ERROR: OPENAI_API_KEY not set"; exit 1; fi
echo "OPENAI_API_KEY: set"
code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 15 https://api.openai.com/v1/models)
echo "api.openai.com HTTP status: $code (401 = reachable)"
if [ "$code" = "000" ]; then echo "ERROR: cannot reach api.openai.com"; exit 1; fi

if [ -n "$SNAPSHOT_ARG" ]; then
  SNAPSHOT=$SNAPSHOT_ARG
else
  SNAPSHOT=$(ls -d results/alfworld/exp_alfworld_memrl_bank_*/local_cache/snapshot 2>/dev/null | sort | tail -n 1)
fi
if [ -z "$SNAPSHOT" ] || [ ! -d "$SNAPSHOT" ]; then echo "ERROR: no bank snapshot found (got '$SNAPSHOT')"; exit 1; fi
echo "bank snapshot: $SNAPSHOT"

OUT=results/survey/bank_$SLURM_JOB_ID
python run/survey_bank.py --config "$CONFIG" --snapshot "$SNAPSHOT" --out_dir "$OUT"
status=$?
echo "survey exit status: $status"
[ -f "$OUT/survey_summary.json" ] && cat "$OUT/survey_summary.json"
if grep -qE "Traceback|ERROR" "$OUT/experiment.log" 2>/dev/null; then
  echo "ERROR lines in $OUT/experiment.log:"; grep -E "Traceback|ERROR" "$OUT/experiment.log" | head -20
  exit 1
fi
exit $status
