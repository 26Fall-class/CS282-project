#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
mkdir -p "$RUN_ROOT"
cd "$RUN_ROOT"
test -s "$RABBIT_PT" || bash "$REPRO/scripts/convert.sh"
run() { "$py" -u "$REPRO/moth/$1.py" "${@:2}"; }
run moth_cpu
run summarize
run basis_probe fit
run basis_probe evaluate
run raw_basis
run verify_batches
