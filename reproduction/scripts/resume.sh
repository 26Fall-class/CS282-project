#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
cd "$RUN_ROOT/friends5"
sha256sum -c split.sha256
export SAFE="${SAFE:-$PWD/p3}"
case "${1:-}" in
  --check) exec "$py" -u "$REPRO/friends/resume.py" --check ;;
  --run)
    mkdir -p p3_resumed
    exec 9>p3_resumed/resume.lock
    flock -n 9 || exit 2
    test ! -e p3_resumed/training_done || { echo 'Training already complete'; exit 1; }
    "$py" -u "$REPRO/friends/resume.py" >> p3_resumed/train.log 2>&1 ;;
  *) echo 'Use --check or --run'; exit 2 ;;
esac
