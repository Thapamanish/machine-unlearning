#!/usr/bin/env bash
set -euo pipefail
# run: 002_setup_tf215_2026-11-21
# Isolated setup + GPU and mathematical checks. No training in this job.
bash scripts/setup_tf215.sh
bash scripts/tf_python.sh scripts/check_tf215.py
