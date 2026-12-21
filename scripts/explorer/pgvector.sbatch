#!/bin/bash
# Build the PostgreSQL + pgvector image the retrieval benchmark runs on (CPU only).
# Apptainer must unpack on node-local /tmp; building on /scratch times out.
#   sbatch scripts/explorer/pgvector.sbatch
#SBATCH --job-name=ada-pgvector
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/%u/ada/logs/%x-%j.out
set -euo pipefail
export APPTAINER_TMPDIR=/tmp/$USER-apptainer APPTAINER_CACHEDIR=/tmp/$USER-apptainer-cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
apptainer pull /tmp/$USER-pgvector.sif docker://pgvector/pgvector:1.0.0-pg17
mv /tmp/$USER-pgvector.sif /scratch/$USER/ada/pgvector.sif
apptainer exec /scratch/$USER/ada/pgvector.sif postgres --version
rm -rf "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
