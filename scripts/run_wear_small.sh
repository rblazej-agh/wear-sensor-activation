#!/bin/bash
# Full sensor-config comparison on WEAR (all 18 LOSO splits, small models, 50 Hz)
cd "$(dirname "$0")/.."
python3 -m harpipe.run --config configs/experiments/wear_sensors.yaml "$@"
python3 -m harpipe.analysis --results results
