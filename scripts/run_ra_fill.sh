#!/bin/bash
# Fill grid: single-ra runs for lstm / LITEWAY / TinierHAR (54 runs, 18 LOSO splits each).
# Completed runs are skipped automatically, safe to re-run. Clean log: one line per run.
cd "$(dirname "$0")/.."
python3 -m harpipe.run --config configs/experiments/wear_ra_fill.yaml 2>&1 \
  | tr '\r' '\n' \
  | grep --line-buffered -E "run |skip |FAILED" \
  | awk '{ print strftime("%H:%M:%S"), $0; fflush(); }' \
  | tee logs/ra_fill.log
