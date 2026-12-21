# Sourced by every Explorer job: paths, caches and helpers.
#   in_image <cmd...>   run inside the vLLM image (CUDA compat libs on pre-580 drivers)
#   ada <args...>       run Python from this project's venv against the job's source tree
export ADA_ROOT=${ADA_ROOT:-/scratch/$USER/ada}
export ADA_SIF=${ADA_SIF:-/scratch/$USER/icp/vllm.sif}
export HF_HOME=$ADA_ROOT/hf HF_HUB_CACHE=$ADA_ROOT/hf/hub HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export XDG_CACHE_HOME=$ADA_ROOT/cache TRITON_CACHE_DIR=$ADA_ROOT/cache/triton VLLM_CACHE_ROOT=$ADA_ROOT/cache/vllm
export TORCHINDUCTOR_CACHE_DIR=$ADA_ROOT/cache/inductor
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1  # ~/.local has an old torch
export no_proxy=localhost,127.0.0.1${no_proxy:+,$no_proxy} NO_PROXY=localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}
mkdir -p "$ADA_ROOT/logs" "$ADA_ROOT/results" "$XDG_CACHE_HOME"
# The image's CUDA 13 user-mode driver needs driver >= 580; older nodes use its compat libs.
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1 || true)
export ADA_CUDA_COMPAT=0
if [ -n "$DRIVER" ] && [ "$DRIVER" -lt 580 ]; then ADA_CUDA_COMPAT=1; fi

in_image() {
  apptainer exec --nv --bind "/scratch/$USER" --pwd "$PWD" "$ADA_SIF" bash -c '
    if [ "$ADA_CUDA_COMPAT" = 1 ]; then export LD_LIBRARY_PATH=/usr/local/cuda/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}; fi
    exec "$@"' _ "$@"
}
ada() { PYTHONPATH="$PWD" "$ADA_ROOT/venv/bin/python" "$@"; }
export -f in_image ada
