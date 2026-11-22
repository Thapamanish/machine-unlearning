#!/usr/bin/env bash
set -euo pipefail
# run: 001_environment_2026-11-21
# Diagnostics only: no installations or model training.
python3 scripts/inspect_environment.py
python3 scripts/inspect_accelerators.py
