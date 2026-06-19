#!/bin/bash
# Score the existing final-method and baseline artifacts on the visible train
# and held-out test evaluation slices.

set -e
set -u

cd "$(dirname "$0")/.."

bash scripts/evaluate_train.sh "$(pwd)/checkpoints"
bash scripts/evaluate_test.sh "$(pwd)/checkpoints"
