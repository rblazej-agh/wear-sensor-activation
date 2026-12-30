#!/bin/bash
# Sampling-rate ablation on WEAR (arm+leg sensors, 10/25/50 Hz)
cd "$(dirname "$0")/.."
python3 -m harpipe.run --config configs/experiments/wear_rates.yaml "$@"
