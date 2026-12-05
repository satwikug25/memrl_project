#!/bin/bash
#SBATCH --account=ssm27-ic
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=smoke
#SBATCH --output=logs/%x-%j.out

cd /scratch/ssm27/memrl_project/memrl
source .venv/bin/activate
nvidia-smi
vllm serve Qwen/Qwen3-8B --port 8000 > ../logs/vllm-$SLURM_JOB_ID.log 2>&1 &
until curl -s localhost:8000/v1/models > /dev/null; do sleep 10; done
echo "vLLM is up"
curl -s localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-8B","messages":[{"role":"user","content":"Say hello"}],"max_tokens":20}'