#!/bin/bash
# Claim checking and reports for judged runs (the second half of judge.sbatch), for
# re-running MiniCheck without repeating the LLM judge.
#   sbatch scripts/explorer/minicheck.sbatch <agent results dir>...
#SBATCH --job-name=ada-minicheck
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/ada/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/explorer/env.sh
for runs in "$@"; do
  work=$runs/judge
  ada -m evals.judge pairs --work "$work"
  in_image env PYTHONNOUSERSITE=1 MINICHECK_TOKENIZER=$ADA_ROOT/minicheck-tokenizer python3 evals/minicheck.py "$work/pairs.jsonl" "$work/minicheck.jsonl"
  in_image env PYTHONNOUSERSITE=1 MINICHECK_TOKENIZER=$ADA_ROOT/minicheck-tokenizer python3 evals/minicheck.py "$work/validate_pairs.jsonl" "$work/validate_scores.jsonl"
  ada -m evals.judge report --work "$work" --out "$runs/summary.json"
  ada -m evals.judge validate-report --work "$work" --out "$runs/judge-validation.json"
done
