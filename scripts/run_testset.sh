#!/bin/bash
# Full test-set (unseen s18-s23) suite: placement grid, rates, faults, MC-dropout.
# Safe to re-run (completed runs are skipped).
cd "$(dirname "$0")/.."
python3 -m harpipe.run --config configs/experiments/wear_testset.yaml 2>&1 | tee logs/testset.log
python3 -m harpipe.run --config configs/experiments/wear_testset_extra.yaml 2>&1 | tee logs/testset_extra.log
python3 -m harpipe.run --config configs/experiments/wear_testset_faults.yaml 2>&1 | tee logs/testset_faults.log
python3 -m harpipe.run --config configs/experiments/wear_testset_uncertainty.yaml 2>&1 | tee logs/testset_uncertainty.log
HARPIPE_RESULTS=results_testset python3 scripts/make_combined.py 2>&1 | tail -1
HARPIPE_RESULTS=results_testset python3 scripts/make_extra_figures.py 2>&1 | tail -1
