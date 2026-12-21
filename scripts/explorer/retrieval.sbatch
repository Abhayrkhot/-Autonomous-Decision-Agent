#!/bin/bash
# Retrieval benchmark on BEIR FiQA: PostgreSQL + pgvector (Apptainer, node-local data),
# Qwen3-Embedding-0.6B and bge-reranker-v2-m3 on vLLM, all on this job's GPU node.
#   sbatch scripts/explorer/retrieval.sbatch [extra evals.retrieval_bench args...]
#SBATCH --job-name=ada-retrieval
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
source scripts/explorer/postgres.sh
start_postgres
DSN=postgresql://postgres@127.0.0.1:$PGPORT/agent
start_vllm Qwen/Qwen3-Embedding-0.6B "$EMBED_PORT" 0.15 --runner pooling --max-model-len 8192
start_vllm BAAI/bge-reranker-v2-m3 "$RERANK_PORT" 0.15 --runner pooling --max-model-len 8192
out=$ADA_ROOT/results/retrieval-fiqa-$SLURM_JOB_ID.json
ada -m evals.retrieval_bench --dsn "$DSN" \
  --embed-url "http://127.0.0.1:$EMBED_PORT/v1" --rerank-url "http://127.0.0.1:$RERANK_PORT/v1" \
  --out "$out" "$@"
echo "wrote $out"
