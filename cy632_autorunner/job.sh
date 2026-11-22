#!/usr/bin/env bash
set -euo pipefail
# run: 008_references_imbalanced_42
# One reference check paired to the existing imbalanced seed-42 checkpoint.
bash scripts/tf_python.sh experiment/references.py --source runs/aware_imbalanced_42 --output runs/references_imbalanced_42
mkdir -p results/references_imbalanced_42
cp runs/references_imbalanced_42/metrics.json results/references_imbalanced_42/metrics.json
