#!/usr/bin/env bash
set -euo pipefail
# run: 003_small_baseline_2026-11-21
# One balanced pilot; official test data is not evaluated.
mkdir -p results/tf215_setup
bash scripts/tf_python.sh -m pip list --format=json > results/tf215_setup/metrics_packages.json
bash scripts/tf_python.sh scripts/small_baseline.py --config configs/small_baseline.json --output runs/pilot_001
