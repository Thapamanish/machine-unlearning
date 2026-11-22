#!/usr/bin/env bash
set -euo pipefail
# run: 004_verify_saved_pilot_2026-11-21
# No training: reload the two saved checkpoints and reproduce validation metrics.
bash scripts/tf_python.sh scripts/verify_pilot.py --run runs/pilot_001
mkdir -p results/pilot_001
cp runs/pilot_001/metrics.json runs/pilot_001/metrics_steps.csv runs/pilot_001/metrics_batches.csv results/pilot_001/
cp results/tf215_setup/metrics_packages.json results/pilot_001/metrics_packages.json
