#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -e upstream/MachineUnlearning ]; then
    echo "upstream/MachineUnlearning already exists; leaving it unchanged."
    exit 0
fi
git clone --filter=blob:none --no-checkout https://github.com/alewarne/MachineUnlearning.git upstream/MachineUnlearning
git -C upstream/MachineUnlearning sparse-checkout set --no-cone '/*' '!/models/' '!/train_test_data/'
git -C upstream/MachineUnlearning checkout --detach 10fadb2dc1ac0128b56b4450907c4affb508a8f2
