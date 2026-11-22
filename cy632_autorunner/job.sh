#!/usr/bin/env bash
set -euo pipefail
# run: 011_schedule_validation
# Six additional 20-epoch corrected-data curves. Seed 42 curves already exist.
for seed in 43 44 45; do
  for condition in balanced imbalanced; do
    output="epochs_${condition}_${seed}"
    bash scripts/tf_python.sh experiment/retraining_epochs.py --source "runs/aware_${condition}_${seed}" --output "runs/$output" --epochs 20
    mkdir -p "results/$output"; cp "runs/$output/metrics.json" "results/$output/metrics.json"
  done
done
