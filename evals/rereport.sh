#!/bin/bash
# Recompute results/agent-vN/summary.json from the committed verdicts and MiniCheck
# scores (no GPU): python -m evals.judge needs them unpacked next to rebuilt pairs.
#   bash evals/rereport.sh results/agent-v1 [results/agent-v2 ...]
set -euo pipefail
for round in "$@"; do
  work=$(mktemp -d)
  gunzip -c "$round/judged.jsonl.gz" > "$work/judged.jsonl"
  gunzip -c "$round/minicheck.jsonl.gz" > "$work/minicheck.jsonl"
  python -m evals.judge pairs --work "$work" >/dev/null
  python -m evals.judge report --work "$work" --out "$round/summary.json" >/dev/null
  rm -rf "$work"
  echo "rebuilt $round/summary.json"
done
