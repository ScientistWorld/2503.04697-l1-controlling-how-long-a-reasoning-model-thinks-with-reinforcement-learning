#!/bin/bash
# Held-out test (no arguments). Scores every method on disk: each outputs/<name>/ directory
# (and every method name reported in scoring/scores_train.json / scoring/scores.json).
# A method is outputs/<name>/submission.json pointing at a checkpoint + prompt templates;
# eval/test/evaluate.py samples it on the hidden problems itself (vLLM, needs a GPU when any
# submission is valid), grades against a key it loads after generation, and writes
# scoring/scores_test.json. Methods without a valid submission get worst values everywhere.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_test.json
python3 eval/test/evaluate.py --output scoring/scores_test.json
