#!/usr/bin/env bash
set -euo pipefail
# run: 015_validation_checkpoint_audit
# Validation partition only; never evaluate the official test set in this job.
bash scripts/tf_python.sh experiment/evaluate_saved.py --phase validation-audit --output results/validation_audit_001
