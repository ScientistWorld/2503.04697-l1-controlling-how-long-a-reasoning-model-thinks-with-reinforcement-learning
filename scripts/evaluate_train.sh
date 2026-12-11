#!/bin/bash
# Development (train-slice) evaluation (no arguments): same protocol as the held-out test,
# on the visible problems in eval/train/. Scores every outputs/<name>/submission.json and
# writes scoring/scores_train.json.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_train.json
python3 eval/train/evaluate.py --output scoring/scores_train.json
