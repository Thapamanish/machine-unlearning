#!/usr/bin/env bash
set -euo pipefail
# run: 006_class_aware_balanced_seed42
# One balanced comparison; validation only.
bash scripts/tf_python.sh experiment/compare.py --condition balanced --seed 42 --output runs/aware_balanced_42
mkdir -p results/aware_balanced_42
cp runs/aware_balanced_42/metrics.json results/aware_balanced_42/metrics.json
