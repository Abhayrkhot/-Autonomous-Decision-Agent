#!/bin/bash
# Semantic evaluation: gpt-oss-120b judges agent records and MiniCheck scores claims;
# then both are checked against human labels on LLM-AggreFact.
#   sbatch scripts/explorer/judge.sbatch <agent results dir>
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
runs=$1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
start_vllm openai/gpt-oss-120b "$JUDGE_PORT" 0.8 --max-model-len 32768
export JUDGE_BASE_URL=http://127.0.0.1:$JUDGE_PORT/v1 JUDGE_MODEL=openai/gpt-oss-120b
export JUDGE_EXTRA_BODY='{"reasoning_effort": "medium"}'
work=$runs/judge
ada -m evals.judge prepare --runs "$runs"/*.json --out "$work"
ada -m evals.judge validate --out "$work"
stop_vllms
in_image env PYTHONNOUSERSITE=1 MINICHECK_TOKENIZER=$ADA_ROOT/minicheck-tokenizer python3 evals/minicheck.py "$work/pairs.jsonl" "$work/minicheck.jsonl"
in_image env PYTHONNOUSERSITE=1 MINICHECK_TOKENIZER=$ADA_ROOT/minicheck-tokenizer python3 evals/minicheck.py "$work/validate_pairs.jsonl" "$work/validate_scores.jsonl"
ada -m evals.judge report --work "$work" --out "$runs/summary.json"
ada -m evals.judge validate-report --work "$work" --out "$runs/judge-validation.json"
echo "wrote $runs/summary.json and $runs/judge-validation.json"
