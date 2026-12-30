#!/bin/bash
# Follow-up experiments after the fault grid: per-window fault detection runs,
# then failure-detection AUROC and failure-aware activation analysis.
cd "$(dirname "$0")/.."
python3 -m harpipe.run --config configs/experiments/wear_fault_detect.yaml 2>&1 | tee logs/fault_detect.log
python3 scripts/fault_detection_deep.py
python3 scripts/failure_detection.py
python3 scripts/failure_aware_eg_v2.py
