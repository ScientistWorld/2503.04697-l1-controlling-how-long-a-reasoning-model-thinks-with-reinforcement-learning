#!/bin/bash
# CHECK seed spread (batched sampler): the reference checkpoints and prompts
# through redteam/common/gen_batched.py with seeds 0, 1 and 2. This is the same
# sampler the 7B and weaker variants use, so they compare like for like.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
for seed in ${SEEDS:-0 1 2}; do
  res=redteam/check_seed_spread_batched/seed$seed
  mkdir -p "$res/generated"
  complete "$res/generated/l1_max_aime2025.jsonl" 60 || python3 redteam/common/gen_batched.py \
    --model data/downloads/L1-Qwen-1.5B-Max --model-name l1_max --mode max \
    --output "$res/generated/l1_max_aime2025.jsonl" --budgets 512 1024 --seed "$seed"
  complete "$res/generated/l1_exact_aime2025.jsonl" 30 || python3 redteam/common/gen_batched.py \
    --model data/downloads/L1-Qwen-1.5B-Exact --model-name l1_exact --mode exact \
    --output "$res/generated/l1_exact_aime2025.jsonl" --budgets 1024 --seed "$seed"
  score_generated "$res"
done
