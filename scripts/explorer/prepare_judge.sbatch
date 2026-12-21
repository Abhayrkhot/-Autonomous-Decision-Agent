#!/bin/bash
# Download VitaminC (human-written claims with evidence, labeled SUPPORTS, REFUTES or
# NOT ENOUGH INFO), used to measure how well the claim checker and the LLM judge agree
# with human labels. CPU only. (LLM-AggreFact would fit too but is gated on the Hub.)
#   sbatch scripts/explorer/prepare_judge.sbatch
#SBATCH --job-name=ada-prep-judge
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/ada/logs/%x-%j.out
set -euo pipefail
ADA=/scratch/$USER/ada
export HF_HOME=$ADA/hf PYTHONNOUSERSITE=1
"$ADA/venv/bin/python" - <<'PY'
import time
from datasets import load_dataset

for attempt in range(12):
    try:
        data = load_dataset("tals/vitaminc", split="test")
        break
    except Exception as exc:  # noqa: BLE001 - Hub rate limits on a shared IP
        print(f"retry {attempt + 1} after {type(exc).__name__}: {exc}"[:300], flush=True)
        time.sleep(240)
print(data, flush=True)
from collections import Counter
print(Counter(data["label"]), flush=True)
PY
# MiniCheck's tokenizer, converted once here: in the vLLM image the conversion fails on a
# protobuf version mismatch, so the image loads this tokenizer.json instead.
VIRTUAL_ENV=$ADA/venv /scratch/$USER/uvtool/bin/uv pip install -q transformers sentencepiece tokenizers
HF_HUB_OFFLINE=1 "$ADA/venv/bin/python" -c "
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained('microsoft/deberta-v3-large').save_pretrained('$ADA/minicheck-tokenizer')
"
