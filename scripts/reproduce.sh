#!/bin/bash
# Reproduce the gym's reference end to end (GPU; data/models from scripts/download.sh).
#   1. register the paper's method (released LCPO checkpoints) as outputs/l1
#   2. development slice: baselines (built if absent) + l1 -> scoring/scores_train.json (+ scores.json)
#   3. held-out slice:    baselines (built if absent) + l1 -> scoring/scores_test.json
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/method.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
python3 validate.py || true
