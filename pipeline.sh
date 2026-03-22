#!/usr/bin/env sh
set -eu

SCRIPT_START=$(date +%s)

log_elapsed() {
  now=$(date '+%Y-%m-%d %H:%M:%S')
  elapsed=$(( $(date +%s) - SCRIPT_START ))
  hours=$(( elapsed / 3600 ))
  minutes=$(( (elapsed % 3600) / 60 ))
  printf '[%s] done: %s | total: %02dh:%02dm\n' "$now" "$1" "$hours" "$minutes"
}

./download.sh
log_elapsed download

python3 ./combine_features.py
log_elapsed combine_features

python3 ./select_features.py
log_elapsed select_features

python3 ./predict.py oof
log_elapsed predict_oof

python3 ./predict.py submit
log_elapsed predict_submit
