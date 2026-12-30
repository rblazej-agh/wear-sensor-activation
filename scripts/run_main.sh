#!/bin/bash
# Main experiment queue: sensor-placement main grid -> rate ablation -> MC-dropout uncertainty.
# Completed runs are skipped automatically, so this is safe to re-run.
cd "$(dirname "$0")/.."
python3 -m harpipe.run --config configs/experiments/wear_main.yaml 2>&1 | tee logs/main.log
python3 -m harpipe.run --config configs/experiments/wear_main_rates.yaml 2>&1 | tee logs/main_rates.log
python3 -m harpipe.run --config configs/experiments/wear_uncertainty.yaml 2>&1 | tee logs/main_uncertainty.log
