#!/usr/bin/env bash
set -euo pipefail
# run: 010_factorial_and_epoch_check
# Remaining cells, matched seeds; validation only.
for seed in 42 43 44 45; do
  for condition in balanced imbalanced; do
    if [ "$condition" = balanced ]; then rate=50; else rate=10; fi
    output="factorial_${condition}_${rate}_${seed}"
    bash scripts/tf_python.sh experiment/compare.py --config "configs/${condition}_${rate}pct.json" --condition "$condition" --seed "$seed" --output "runs/$output"
    mkdir -p "results/$output"; cp "runs/$output/metrics.json" "results/$output/metrics.json"
    ref="reference_${condition}_${rate}_${seed}"
    bash scripts/tf_python.sh experiment/references.py --source "runs/$output" --output "runs/$ref"
    mkdir -p "results/$ref"; cp "runs/$ref/metrics.json" "results/$ref/metrics.json"
  done
done
for condition in balanced imbalanced; do
  output="epochs_${condition}_42"
  bash scripts/tf_python.sh experiment/retraining_epochs.py --source "runs/aware_${condition}_42" --output "runs/$output" --epochs 20
  mkdir -p "results/$output"; cp "runs/$output/metrics.json" "results/$output/metrics.json"
done
