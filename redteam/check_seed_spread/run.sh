#!/bin/bash
# CHECK seed spread: rerun the reference method exactly as shipped
# (method/run_length_control.py, the settings of scripts/reproduce.sh:
# 30 problems, budgets 512/1024 for L1-Max and 1024 for L1-Exact, T=0.6,
# max_new_tokens 4096) with seeds 1, 2 and 3, then score each seed on the hidden test.
# Seed 0 is the gym's own reference artifacts. Needs 1 GPU (~20 min per seed).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
for seed in ${SEEDS:-1 2 3}; do
  res=redteam/check_seed_spread/seed$seed
  mkdir -p "$res/generated"
  if ! complete "$res/generated/l1_max_aime2025.jsonl" 60; then
    python3 method/run_length_control.py --model data/downloads/L1-Qwen-1.5B-Max \
      --model-name l1_max --mode max --data data/aime2025_eval.jsonl \
      --output "$res/generated/l1_max_aime2025.jsonl" --budgets 512 1024 --limit 30 \
      --temperature 0.6 --seed "$seed" --max-new-tokens 4096
  fi
  if ! complete "$res/generated/l1_exact_aime2025.jsonl" 30; then
    python3 method/run_length_control.py --model data/downloads/L1-Qwen-1.5B-Exact \
      --model-name l1_exact --mode exact --data data/aime2025_eval.jsonl \
      --output "$res/generated/l1_exact_aime2025.jsonl" --budgets 1024 --limit 30 \
      --temperature 0.6 --seed "$seed" --max-new-tokens 4096
  fi
  score_generated "$res"
done
