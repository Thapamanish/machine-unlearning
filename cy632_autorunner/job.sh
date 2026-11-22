#!/usr/bin/env bash
set -euo pipefail
# run: 005_class_aware_imbalanced_seed42
# One imbalanced comparison; validation only.
bash scripts/tf_python.sh experiment/compare.py --condition imbalanced --seed 42 --output runs/aware_imbalanced_42
mkdir -p results/aware_imbalanced_42
cp runs/aware_imbalanced_42/metrics.json results/aware_imbalanced_42/metrics.json
