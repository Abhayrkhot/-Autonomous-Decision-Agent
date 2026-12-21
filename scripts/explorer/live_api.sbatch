#!/bin/bash
# Live end-to-end check of the deployed path on one GPU node: PostgreSQL + pgvector,
# Qwen3-Embedding, bge-reranker and the agent model on vLLM, then the application's
# own API (uvicorn) and worker processes in openai mode, driven over HTTP.
#   sbatch scripts/explorer/live_api.sbatch [model]
#SBATCH --job-name=ada-live-api
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/%u/ada/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/explorer/env.sh
source scripts/explorer/serve.sh
source scripts/explorer/postgres.sh
model=${1:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}
agent_settings "$model"
start_postgres
start_vllm Qwen/Qwen3-Embedding-0.6B "$EMBED_PORT" 0.08 --runner pooling --max-model-len 8192
start_vllm BAAI/bge-reranker-v2-m3 "$RERANK_PORT" 0.08 --runner pooling --max-model-len 8192
start_vllm "$model" "$AGENT_PORT" 0.6 --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER"
USER_TOKEN=$(openssl rand -hex 24); REVIEWER_TOKEN=$(openssl rand -hex 24)
export DATABASE_URL=$DSN DEPLOYMENT_MODE=staging
export API_TOKENS_JSON="{\"$USER_TOKEN\":{\"owner_id\":\"live\",\"actor\":\"alice\",\"role\":\"user\"},\"$REVIEWER_TOKEN\":{\"owner_id\":\"live\",\"actor\":\"rita\",\"role\":\"reviewer\"}}"
export AGENT_MODE=openai OPENAI_API_KEY=local-vllm OPENAI_MODEL=$model OPENAI_TEMPERATURE=0.7
export OPENAI_BASE_URL=http://127.0.0.1:$AGENT_PORT/v1 OPENAI_EXTRA_BODY=$AGENT_EXTRA
export EMBEDDING_BASE_URL=http://127.0.0.1:$EMBED_PORT/v1 EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B EMBEDDING_DIMENSIONS=1024
export EMBEDDING_QUERY_PREFIX=$'Instruct: Given a customer\'s insurance question, retrieve policy passages that answer it\nQuery: '
export RERANK_BASE_URL=http://127.0.0.1:$RERANK_PORT/v1 RERANK_MODEL=BAAI/bge-reranker-v2-m3
export WORKER_HEARTBEAT_FILE=/tmp/$USER-ada-heartbeat-$SLURM_JOB_ID
API_PORT=$(( ADA_PORT_BASE + 6 ))
ada -m app.postgres
ada -m uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT" --no-access-log > "$ADA_ROOT/logs/live-api-$SLURM_JOB_ID.log" 2>&1 &
API_PID=$!
ada -m app.worker > "$ADA_ROOT/logs/live-worker-$SLURM_JOB_ID.log" 2>&1 &
WORKER_PID=$!
trap 'kill -TERM $API_PID $WORKER_PID 2>/dev/null || true; stop_postgres; stop_vllms' EXIT
until curl -sf -o /dev/null "http://127.0.0.1:$API_PORT/ready"; do sleep 1; done
out=$ADA_ROOT/results/live-api-$SLURM_JOB_ID.json
ada -m evals.live_api --api "http://127.0.0.1:$API_PORT" --user-token "$USER_TOKEN" --reviewer-token "$REVIEWER_TOKEN" --out "$out"
echo "wrote $out"
