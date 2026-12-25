#!/usr/bin/env bash
# Source from any directory. Set overrides before sourcing.
export REPRO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT="$(dirname "$REPRO")"
export RUN_ROOT="${RUN_ROOT:-$REPRO/output/replay}"
export RABBIT_DATA_ROOT="${RABBIT_DATA_ROOT:-$RUN_ROOT/roi}"
export RABBIT_AUDIO_ROOT="${RABBIT_AUDIO_ROOT:-$PROJECT/data/friends_stimuli}"
export FMRIPREP="${FMRIPREP:-$PROJECT/data/cneuromod.all/friends/fmriprep}"
export FS6_DIR="${FS6_DIR:-$PROJECT/data/fsaverage6}"
export W2V_DIR="${W2V_DIR:-$PROJECT/models/wav2vec2-base-960h}"
export RABBIT_ONNX="${RABBIT_ONNX:-$PROJECT/models/rabbit_fp32.onnx}"
export RABBIT_PT="${RABBIT_PT:-$RUN_ROOT/local_model/model.pt}"
export MOTH_ROOT="${MOTH_ROOT:-$PROJECT/data/moth inconsistency}"
export PYTHONPATH="$REPRO:$PROJECT/rabbit-main/src:$PROJECT/rabbit_innovations/scripts:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="${PYTHON:-python3}"
