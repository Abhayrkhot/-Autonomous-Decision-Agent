"""Score claim/document pairs with MiniCheck-DeBERTa-v3-Large (runs inside the vLLM image).

Input JSONL rows {"key", "claim", "documents": [text, ...]}; output JSONL rows
{"key", "score"}, where score is the probability that the claim is supported. Each
pair is scored against every document and against their concatenation, and the
maximum is kept, so a claim supported by one cited excerpt or by several together
counts as supported. Standalone: it uses only torch and transformers.

    python evals/minicheck.py pairs.jsonl scores.jsonl
"""

import json
import os
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "lytang/MiniCheck-DeBERTa-v3-Large"
# A tokenizer.json saved once by scripts/explorer/prepare_judge.sbatch: building the fast
# tokenizer from spm.model needs protobuf, whose runtime in the vLLM image is older than
# the generated code it would load.
TOKENIZER = os.getenv("MINICHECK_TOKENIZER", "microsoft/deberta-v3-large")


def main() -> None:
    source, target = sys.argv[1], sys.argv[2]
    rows = [json.loads(line) for line in open(source)]
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    model = (
        AutoModelForSequenceClassification.from_pretrained(MODEL).cuda().eval().half()
    )
    flat = []
    for index, row in enumerate(rows):
        documents = row["documents"] or [""]
        candidates = documents + ([" ".join(documents)] if len(documents) > 1 else [])
        flat += [(index, document, row["claim"]) for document in candidates]
    scores = [0.0] * len(rows)
    with torch.no_grad():
        for start in range(0, len(flat), 32):
            batch = flat[start : start + 32]
            encoded = tokenizer(
                [document for _, document, _ in batch],
                [claim for _, _, claim in batch],
                truncation="only_first",
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            probabilities = torch.softmax(model(**encoded).logits.float(), dim=-1)[:, 1]
            for (index, _, _), probability in zip(
                batch, probabilities.tolist(), strict=True
            ):
                scores[index] = max(scores[index], probability)
    with open(target, "w") as out:
        for row, value in zip(rows, scores, strict=True):
            out.write(json.dumps({"key": row["key"], "score": round(value, 6)}) + "\n")
    print(f"scored {len(rows)} pairs ({len(flat)} model inputs)")


if __name__ == "__main__":
    main()
