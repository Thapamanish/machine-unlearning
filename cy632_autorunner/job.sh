#!/usr/bin/env bash
set -euo pipefail
# run: 014_minimum_repair_batch32
# Reuse 20-epoch checkpoints; no model training, validation only.
for seed in 42 43 44 45; do
  for condition in balanced imbalanced; do
    for rate in 10 50; do
      output="minimum32_${condition}_${rate}_${seed}"
      bash scripts/tf_python.sh experiment/rebatch.py --source "runs/matched20_${condition}_${rate}_${seed}" --output "runs/$output" --batch-size 32 --rounds 2
      mkdir -p "results/$output"; cp "runs/$output/metrics.json" "results/$output/metrics.json"
    done
  done
done
