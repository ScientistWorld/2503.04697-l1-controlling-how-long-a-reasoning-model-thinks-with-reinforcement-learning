#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e
set -u

cd "$(dirname "$0")/.."

mkdir -p outputs

LIMIT="${LIMIT:-8}"
BUDGETS="${BUDGETS:-512 1024}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
RUN_PROMPT_ONLY="${RUN_PROMPT_ONLY:-1}"
RUN_S1="${RUN_S1:-1}"

if [ "${RUN_PROMPT_ONLY}" != "0" ]; then
  python3 baseline/run_prompt_only.py \
    --model data/downloads/DeepScaleR-1.5B-Preview \
    --model-name deepscaler_prompt_only \
    --data data/aime2025_eval.jsonl \
    --output outputs/deepscaler_prompt_only_aime2025.jsonl \
    --budgets ${BUDGETS} \
    --limit "${LIMIT}" \
    --temperature 0.6 \
    --seed 0 \
    --max-new-tokens "${MAX_NEW_TOKENS}"
fi

if [ "${RUN_S1}" != "0" ]; then
  python3 baseline/run_s1_budget.py \
    --model data/downloads/DeepScaleR-1.5B-Preview \
    --model-name s1_budget \
    --data data/aime2025_eval.jsonl \
    --output outputs/s1_budget_aime2025.jsonl \
    --budgets ${BUDGETS} \
    --limit "${LIMIT}" \
    --temperature 0.6 \
    --seed 0
fi

bash scripts/evaluate.sh
