#!/bin/bash
# One-time preparation on Explorer (CPU only, so no GPU sits idle while downloading):
# the application's Python environment and the model weights and benchmark data that
# the live evaluation jobs use. Resolved model revisions are printed to the log.
#   sbatch scripts/explorer/prepare.sbatch
#SBATCH --job-name=ada-prep
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/%u/ada/logs/%x-%j.out
set -euo pipefail
ADA=/scratch/$USER/ada
export HF_HOME=$ADA/hf UV_CACHE_DIR=$ADA/uv-cache UV_PYTHON_INSTALL_DIR=$ADA/python PYTHONNOUSERSITE=1
UV=/scratch/$USER/uvtool/bin/uv
cd "$ADA/src"
echo "== env $(date +%T)"
[ -x "$ADA/venv/bin/python" ] || $UV venv --python 3.12 "$ADA/venv"
VIRTUAL_ENV=$ADA/venv $UV pip install -q -r requirements.txt huggingface_hub datasets
"$ADA/venv/bin/python" -c "import app.agent, sys; print('app imports ok', sys.version)"
echo "== models $(date +%T)"
"$ADA/venv/bin/python" - <<'PY'
import time
from huggingface_hub import snapshot_download


def patient(fn, *args, **kwargs):
    # Explorer shares one public IP, so anonymous Hub calls hit rate limits; wait them out.
    for attempt in range(12):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - retried, then re-raised
            print(f"retry {attempt + 1} after {type(exc).__name__}", flush=True)
            time.sleep(240)
    return fn(*args, **kwargs)


models = [
    "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",   # agent model (tool calling)
    "openai/gpt-oss-120b",                    # second agent model and LLM judge
    "Qwen/Qwen3-Embedding-0.6B",              # dense retrieval embeddings
    "BAAI/bge-reranker-v2-m3",                # cross-encoder reranker
    "lytang/MiniCheck-DeBERTa-v3-Large",      # claim support checker
    "microsoft/deberta-v3-large",             # MiniCheck tokenizer base
]
for repo in models:
    path = patient(
        snapshot_download,
        repo,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "*.jinja", "*.bin"],
        ignore_patterns=["original/*", "metal/*", "*.onnx", "onnx/*", "pytorch_model*.bin"] if repo != "lytang/MiniCheck-DeBERTa-v3-Large" else ["*.onnx"],
    )
    print("model", repo, path.rsplit("/", 1)[-1], flush=True)
from datasets import load_dataset
for name in ("corpus", "queries"):
    patient(load_dataset, "BeIR/fiqa", name)
patient(load_dataset, "BeIR/fiqa-qrels")
print("data BeIR/fiqa ok", flush=True)
PY
du -sh "$ADA/hf"
echo "== done $(date +%T)"
