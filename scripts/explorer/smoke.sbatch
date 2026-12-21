#!/bin/bash
# Live smoke test: serve one agent model on this job's GPU and run the agent loop
# against it (the live pytest plus every behavior-suite request), then exit.
#   sbatch scripts/explorer/smoke.sbatch [model]   (default Qwen/Qwen3-30B-A3B-Instruct-2507-FP8)
#SBATCH --job-name=ada-smoke
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/%u/ada/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/explorer/env.sh
source scripts/explorer/serve.sh
model=${1:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}
agent_settings "$model"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
in_image vllm --version
start_vllm "$model" "$AGENT_PORT" 0.85 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER"
export AGENT_MODE=openai OPENAI_API_KEY=local-vllm OPENAI_MODEL=$model
export OPENAI_BASE_URL=http://127.0.0.1:$AGENT_PORT/v1 OPENAI_TEMPERATURE=0 OPENAI_EXTRA_BODY=$AGENT_EXTRA
RUN_LIVE_PROVIDER_TEST=1 ada -m pytest -q -p no:cacheprovider -o addopts= tests/test_provider.py::test_live_provider
out=$ADA_ROOT/results/smoke-${SLURM_JOB_ID}-${model##*/}.json
ada - "$out" <<'PY'
import asyncio, json, sys, time
from app.agent import DecisionAgent
from app.loop import AgentStopped
from app.models import AgentRequest
from app.provider import provider_from_env
from app.storage import InMemoryRunStore

async def main():
    policy = provider_from_env()
    cases = json.load(open("tests/fixtures/evaluation-v1.json"))["cases"]
    rows = []
    for case in cases:
        started = time.perf_counter()
        try:
            r = await DecisionAgent(InMemoryRunStore(), provider=policy).run(AgentRequest.model_validate(case["request"]))
            rows.append({"id": case["id"], "ok": True, "seconds": time.perf_counter() - started,
                         "steps": [(s.tool, s.outcome) for s in r.steps], "action": r.recommended_action,
                         "message": r.message, "citations": r.citations, "generation": r.generation})
        except AgentStopped as exc:
            rows.append({"id": case["id"], "ok": False, "reason": exc.reason,
                         "steps": [(s.tool, s.outcome, s.observation) for s in exc.steps]})
    json.dump(rows, open(sys.argv[1], "w"), indent=2)
    for row in rows:
        print(row["id"], row["ok"], row.get("reason", ""), [s[:2] for s in row["steps"]], round(row.get("seconds", 0), 2))
        print("  ", row.get("action"), "|", row.get("message"))

asyncio.run(main())
PY
echo "wrote $out"
