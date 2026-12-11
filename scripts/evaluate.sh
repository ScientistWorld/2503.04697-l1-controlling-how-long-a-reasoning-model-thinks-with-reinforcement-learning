#!/bin/bash
# Standard evaluation entry point: scores every outputs/<name>/submission.json on the
# visible development problems (eval/train/, same protocol as the held-out test) and writes
# scoring/scores.json. Uses only code in eval/ (never method/). Needs a GPU for sampling.
#
# A method = a checkpoint (Qwen2-1.5B architecture, safetensors) + two prompt templates:
#   outputs/<name>/submission.json
#   {"max":   {"model": "<dir>", "prompt": "... {question} ... {budget} ..."},
#    "exact": {"model": "<dir>", "prompt": "... {question} ... {budget} ..."}}
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
python3 eval/train/evaluate.py --output scoring/scores.json
