#!/usr/bin/env bash
set -euo pipefail
# run: 016_locked_final_test
bash scripts/tf_python.sh experiment/evaluate_saved.py \
  --phase final-test \
  --seal results/validation_audit_001/metrics_audit.json \
  --output results/final_test_001
bash scripts/tf_python.sh experiment/summarize_test.py \
  --input results/final_test_001/metrics_test.json \
  --archive "$HOME/.keras/datasets/cifar-10-batches-py.tar.gz" \
  --output results/final_test_summary_001
