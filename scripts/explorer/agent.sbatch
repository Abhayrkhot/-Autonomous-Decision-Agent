#!/bin/bash
# Agent evaluation: the 64 labeled scenarios through the real agent, with PostgreSQL +
# pgvector, Qwen3-Embedding, bge-reranker and the agent model all on this job's GPU.
# Four configurations: deterministic and model policies, each with hash retrieval and
# with hybrid retrieval plus reranking. Writes one JSON per configuration.
#   sbatch scripts/explorer/agent.sbatch [model] [runs]
#SBATCH --job-name=ada-agent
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
source scripts/explorer/postgres.sh
model=${1:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}
runs=${2:-3}
agent_settings "$model"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
start_postgres
start_vllm Qwen/Qwen3-Embedding-0.6B "$EMBED_PORT" 0.08 --runner pooling --max-model-len 8192
start_vllm BAAI/bge-reranker-v2-m3 "$RERANK_PORT" 0.08 --runner pooling --max-model-len 8192
start_vllm "$model" "$AGENT_PORT" 0.6 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER"
out=$ADA_ROOT/results/agent-$SLURM_JOB_ID
mkdir -p "$out"
export AGENT_MODE=openai OPENAI_API_KEY=local-vllm OPENAI_MODEL=$model
export OPENAI_BASE_URL=http://127.0.0.1:$AGENT_PORT/v1 OPENAI_TEMPERATURE=${ADA_TEMPERATURE:-0.7}
export OPENAI_EXTRA_BODY=$AGENT_EXTRA
hybrid=(--embed-url "http://127.0.0.1:$EMBED_PORT/v1" --rerank-url "http://127.0.0.1:$RERANK_PORT/v1")
ada -m evals.agent_eval --dsn "$DSN" --policy deterministic --out "$out/deterministic-hash.json"
ada -m evals.agent_eval --dsn "$DSN" --policy deterministic "${hybrid[@]}" --out "$out/deterministic-hybrid.json"
ada -m evals.agent_eval --dsn "$DSN" --policy model --runs "$runs" --out "$out/model-hash.json"
ada -m evals.agent_eval --dsn "$DSN" --policy model --runs "$runs" "${hybrid[@]}" --out "$out/model-hybrid.json"
echo "wrote $out"
