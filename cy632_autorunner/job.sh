#!/usr/bin/env bash
set -euo pipefail
# run: 009_remaining_references
# Seven remaining paired references; validation only.
for seed in 42 43 44 45; do
  for condition in balanced imbalanced; do
    if [ "$condition" = imbalanced ] && [ "$seed" = 42 ]; then continue; fi
    output="references_${condition}_${seed}"
    bash scripts/tf_python.sh experiment/references.py --source "runs/aware_${condition}_${seed}" --output "runs/$output"
    mkdir -p "results/$output"
    cp "runs/$output/metrics.json" "results/$output/metrics.json"
  done
done
