#!/bin/bash
#SBATCH --job-name=har-sensors
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --array=0-4

# Example: run the sensor-config grid (or a foundation-model config) on a SLURM cluster.
# Adapt partition/modules to your cluster. Usage:
#   sbatch scripts/slurm_train.sh configs/experiments/wear_sensors.yaml
# or for MOMENT on the supercomputer:
#   sbatch scripts/slurm_train.sh configs/experiments/wear_moment.yaml

CONFIG=${1:-configs/experiments/wear_sensors.yaml}

cd "$(dirname "$0")/.."
mkdir -p logs

# module load python/3.11  # adapt to your cluster
# source .venv/bin/activate  # if using a venv on shared storage

python3 -m harpipe.run --config "$CONFIG" --set "train.num_workers=$SLURM_CPUS_PER_TASK" --set device=cuda
python3 -m harpipe.analysis --results results
