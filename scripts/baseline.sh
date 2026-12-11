#!/bin/bash
# The paper's baselines are owned by the evaluator, so every method is compared with the same,
# unmodifiable baselines (DeepScaleR-1.5B-Preview, the model LCPO starts from):
#   deepscaler_prompt_only : the base model given the same length instruction (paper App. A.5)
#   s1_budget              : S1 budget forcing (paper Sec. 4): think until budget-32 tokens, then a
#                            fixed final-answer cue and a greedy answer inside the budget
# Their per-response records are frozen under eval/{train,test}/baselines/ and rebuilt by the
# evaluators when missing. This script rebuilds the development-slice records (GPU) and rescores.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 eval/train/evaluate.py --build-baselines --output scoring/scores_train.json
