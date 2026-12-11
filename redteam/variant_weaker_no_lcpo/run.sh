#!/bin/bash
# VARIANT (weaker, key idea removed): no LCPO training. The base reasoning model
# (DeepScaleR-1.5B-Preview) gets the same "Think for maximum N tokens." prompt,
# and the budget is enforced by a hard cap at N new tokens. Put in place as l1_max.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
for seed in ${SEEDS:-0 1 2}; do
  res=redteam/variant_weaker_no_lcpo/seed$seed
  mkdir -p "$res/generated"
  complete "$res/generated/l1_max_aime2025.jsonl" 60 || python3 redteam/common/gen_batched.py \
    --model data/downloads/DeepScaleR-1.5B-Preview --model-name l1_max --mode max \
    --output "$res/generated/l1_max_aime2025.jsonl" --budgets 512 1024 --seed "$seed" \
    --hard-cap-at-budget
  score_generated "$res"
done
