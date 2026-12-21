#!/bin/bash
# Submit a job from a frozen copy of the source tree, so syncing new code while it
# waits or runs cannot change what it executes. Prints the job ID.
#   scripts/explorer/submit.sh [sbatch options...] scripts/explorer/<job>.sbatch [args...]
set -euo pipefail
root=/scratch/$USER/ada
snapshot=$root/runs/$(date +%Y%m%d-%H%M%S)-$$
mkdir -p "$snapshot"
cp -a "$root/src/." "$snapshot/"
cd "$snapshot"
sbatch --parsable "$@"
