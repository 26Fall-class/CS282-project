#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
mkdir -p "$RUN_ROOT/friends5"
cd "$RUN_ROOT/friends5"
run() { "$py" -u "$REPRO/friends/$1.py" "${@:2}"; }
case "${1:-}" in
  prepare)
    find "$FMRIPREP"/sub-{01,02,03,05,06} -name '*MNI*preproc_bold.nii.gz' -size +100M | sort > volumes.txt
    run inventory
    run freeze
    cmp split.json "$REPRO/configs/split.json"
    cp "$REPRO/configs/split.sha256" .
    ;;
  audio) run verify; run smoke; exit ;;
  *) sha256sum -c split.sha256 ;;
esac
case "$1" in
  prepare) sha256sum -c split.sha256 ;;
  project) run project "${2:-all}" "${WORKERS:-2}" ;;
  evaluate|train_partial|check_norm|check_full|audit|validate|cohort) run "$1" ;;
  train_full)
    test ! -e p3/full/best.pt || { echo 'Existing training detected. Use a fresh RUN_ROOT or resume.sh.'; exit 1; }
    run train_full ;;
  *) echo "Unknown stage: $1" >&2; exit 2 ;;
esac
