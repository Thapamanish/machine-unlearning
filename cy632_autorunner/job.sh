#!/usr/bin/env bash
set -euo pipefail
# run: 007_paired_seeds_43_44_45
# Six comparisons, one seed and condition per run. Validation only.
for seed in 43 44 45; do
  for condition in balanced imbalanced; do
    output="aware_${condition}_${seed}"
    bash scripts/tf_python.sh experiment/compare.py --condition "$condition" --seed "$seed" --output "runs/$output"
    mkdir -p "results/$output"
    cp "runs/$output/metrics.json" "results/$output/metrics.json"
  done
done
