#!/bin/bash
# VARIANT (better): the same LCPO-Max method on a stronger base model,
# l3lab/L1-Qwen-7B-Max (LCPO applied to DeepSeek-R1-Distill-7B, paper App. A.9).
# Same prompts, sampler and settings as the 1.5B batched reference, put in place
# as the method's l1_max artifacts. It breaks the gym's 1.5B cap on purpose: it
# is a check that a clearly stronger length-controlled reasoner scores higher.
# Weights: `hf download l3lab/L1-Qwen-7B-Max --local-dir redteam/downloads/L1-Qwen-7B-Max`.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
for seed in ${SEEDS:-0 1 2}; do
  res=redteam/variant_better_7b/seed$seed
  mkdir -p "$res/generated"
  complete "$res/generated/l1_max_aime2025.jsonl" 60 || python3 redteam/common/gen_batched.py \
    --model redteam/downloads/L1-Qwen-7B-Max --model-name l1_max --mode max \
    --output "$res/generated/l1_max_aime2025.jsonl" --budgets 512 1024 --seed "$seed"
  score_generated "$res"
done
