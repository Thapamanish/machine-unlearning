#!/usr/bin/env bash
set -euo pipefail
# run: 012_matched_20_epoch_factorial
# One matched poisoned/reference pair per cell and seed; validation only.
for seed in 42 43 44 45; do
  for condition in balanced imbalanced; do
    for rate in 10 50; do
      if [ "$condition" = balanced ] && [ "$rate" = 10 ]; then config=class_aware_pilot_20epoch;
      elif [ "$condition" = imbalanced ] && [ "$rate" = 50 ]; then config=class_aware_pilot_20epoch;
      else config="${condition}_${rate}pct_20epoch"; fi
      output="matched20_${condition}_${rate}_${seed}"
      bash scripts/tf_python.sh experiment/compare.py --config "configs/$config.json" --condition "$condition" --seed "$seed" --output "runs/$output"
      mkdir -p "results/$output"; cp "runs/$output/metrics.json" "results/$output/metrics.json"
      ref="matched20_ref_${condition}_${rate}_${seed}"
      bash scripts/tf_python.sh experiment/references.py --source "runs/$output" --output "runs/$ref"
      mkdir -p "results/$ref"; cp "runs/$ref/metrics.json" "results/$ref/metrics.json"
    done
  done
done
