#!/bin/bash
# Semantic evaluation: gpt-oss-120b judges agent records and MiniCheck scores claims;
# then both are checked against human labels on VitaminC (once, in the first directory).
#   sbatch scripts/explorer/judge.sbatch <agent results dir>...
#SBATCH --job-name=ada-judge
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/ada/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/explorer/env.sh
source scripts/explorer/serve.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
start_vllm openai/gpt-oss-120b "$JUDGE_PORT" 0.8 --max-model-len 32768
export JUDGE_BASE_URL=http://127.0.0.1:$JUDGE_PORT/v1 JUDGE_MODEL=openai/gpt-oss-120b
export JUDGE_EXTRA_BODY='{"reasoning_effort": "medium"}'
first=$1
for runs in "$@"; do
  ada -m evals.judge prepare --runs "$runs"/deterministic-*.json "$runs"/model-*.json --out "$runs/judge"
done
ada -m evals.judge validate --out "$first/judge"
stop_vllms
mc() { in_image env PYTHONNOUSERSITE=1 MINICHECK_TOKENIZER=$ADA_ROOT/minicheck-tokenizer python3 evals/minicheck.py "$@"; }
for runs in "$@"; do
  mc "$runs/judge/pairs.jsonl" "$runs/judge/minicheck.jsonl"
  ada -m evals.judge report --work "$runs/judge" --out "$runs/summary.json"
done
mc "$first/judge/validate_pairs.jsonl" "$first/judge/validate_scores.jsonl"
ada -m evals.judge validate-report --work "$first/judge" --out "$first/judge-validation.json"
echo "judged $*"
