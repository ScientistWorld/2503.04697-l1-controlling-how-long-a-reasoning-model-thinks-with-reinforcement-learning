#!/bin/bash
# VARIANT (weaker, less training): L1-Max is L1-Exact plus 120 more RL steps
# with the max-budget objective (paper Sec. 4). This puts the L1-Exact
# checkpoint, without those steps, in the l1_max slot with the same max-budget prompt.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
for seed in ${SEEDS:-0 1 2}; do
  res=redteam/variant_weaker_less_training/seed$seed
  mkdir -p "$res/generated"
  complete "$res/generated/l1_max_aime2025.jsonl" 60 || python3 redteam/common/gen_batched.py \
    --model data/downloads/L1-Qwen-1.5B-Exact --model-name l1_max --mode max \
    --output "$res/generated/l1_max_aime2025.jsonl" --budgets 512 1024 --seed "$seed"
  score_generated "$res"
done
