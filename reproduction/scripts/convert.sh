#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
mkdir -p "$RUN_ROOT/local_model"
test ! -e "$RABBIT_PT" || { echo "Already exists: $RABBIT_PT"; exit 1; }
"$py" "$PROJECT/rabbit_innovations/scripts/convert_onnx_to_pt.py" --onnx "$RABBIT_ONNX" --out-ckpt "$RABBIT_PT" --out-bases-dir "$RUN_ROOT/local_model/bases" --out-cfg "$RUN_ROOT/local_model/config.yaml"
