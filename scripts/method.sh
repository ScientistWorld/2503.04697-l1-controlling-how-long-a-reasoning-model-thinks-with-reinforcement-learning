#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e
set -u

cd "$(dirname "$0")/.."

mkdir -p outputs

LIMIT="${LIMIT:-8}"
BUDGETS="${BUDGETS:-512 1024}"
EXACT_BUDGETS="${EXACT_BUDGETS:-1024}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

python3 method/run_length_control.py \
  --model data/downloads/L1-Qwen-1.5B-Max \
  --model-name l1_max \
  --mode max \
  --data data/aime2025_eval.jsonl \
  --output outputs/l1_max_aime2025.jsonl \
  --budgets ${BUDGETS} \
  --limit "${LIMIT}" \
  --temperature 0.6 \
  --seed 0 \
  --max-new-tokens "${MAX_NEW_TOKENS}"

python3 method/run_length_control.py \
  --model data/downloads/L1-Qwen-1.5B-Exact \
  --model-name l1_exact \
  --mode exact \
  --data data/aime2025_eval.jsonl \
  --output outputs/l1_exact_aime2025.jsonl \
  --budgets ${EXACT_BUDGETS} \
  --limit "${LIMIT}" \
  --temperature 0.6 \
  --seed 0 \
  --max-new-tokens "${MAX_NEW_TOKENS}"

bash scripts/evaluate.sh
