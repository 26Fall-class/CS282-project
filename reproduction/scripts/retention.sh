#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
case "${1:-}" in
  cache) "$py" -u "$REPRO/moth/cache_joint.py" ;;
  baseline)
    PYTHONPATH="$REPRO/friends:$PYTHONPATH" "$py" - <<'PY'
import retention as r
r.configure()
model, _ = r.restore(r.BASE, r.exp.ONNX_PT_CKPT)
print("P0 shared", r.friends(model.cuda().eval(), "cuda")["mean"])
PY
    ;;
  train|evaluate)
    mode="$1"
    shift
    if [[ "$mode" == train ]]; then set -- --train-missing "$@"; fi
    "$py" -u "$REPRO/friends/retention.py" "$@"
    ;;
  *) echo 'Usage: retention.sh cache|baseline|train|evaluate [--arms ...]' >&2; exit 2 ;;
esac
