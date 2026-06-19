#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e
set -u

cd /home/user

python3 data/prepare_aime2025.py

# Add the S1 budget-forcing baseline to the existing full AIME2025 artifacts.
# Full-scale paper training uses method/l1/main_ppo.py with LCPO/GRPO rewards;
# this job only runs the newly added hand-engineered baseline.
python3 baseline/run_s1_budget.py \
  --model data/downloads/DeepScaleR-1.5B-Preview \
  --model-name s1_budget \
  --data data/aime2025_eval.jsonl \
  --output outputs/s1_budget_aime2025.jsonl \
  --budgets 512 1024 \
  --limit 30 \
  --temperature 0.6 \
  --seed 0

bash scripts/evaluate.sh

python3 validate.py --compare
