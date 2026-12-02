#!/bin/bash
set -e
REPO=/scratch/ssm27/memrl_project
case "$1" in
  submit) git push && ssh icc "cd $REPO && git pull && mkdir -p logs && sbatch $2" ;;
  status) ssh icc "squeue -u ssm27" ;;
  log)    ssh icc "tail -n 100 $REPO/logs/*-$2.out" ;;
  cancel) ssh icc "scancel $2" ;;
  fetch)  rsync -avz icc:$REPO/memrl/results/ ./results/ ;;
esac