#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
stage() { bash "$REPRO/scripts/friends.sh" "$@"; }
test -s "$RABBIT_PT" || { echo 'Run scripts/convert.sh first or set RABBIT_PT.' >&2; exit 1; }
for dir in p0 p2 p3 p3_resumed; do
    if [[ -e "$RUN_ROOT/friends5/$dir" ]]; then
        echo "Found $dir. Choose a fresh RUN_ROOT or run individual stages." >&2
        exit 1
    fi
done
stage prepare
stage project all
stage evaluate
stage train_partial
stage check_full
stage audit
stage train_full
export FRIENDS_RUN=p3
stage validate
stage cohort
stage audit
