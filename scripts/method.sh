#!/bin/bash
# The paper's method: LCPO-trained L1 checkpoints, registered as the method "l1".
#
# LCPO training itself is the official implementation in method/l1 (GRPO via verl):
#   method/l1/scripts/train/run_l1_exact.sh  (700 steps, Eq. 1, from DeepScaleR-1.5B-Preview)
#   method/l1/scripts/train/run_l1_max.sh    (120 more steps, Eq. 2 + Eq. 1)
# It needs a multi-GPU node; this gym uses the authors' released checkpoints
# (l3lab/L1-Qwen-1.5B-Max, l3lab/L1-Qwen-1.5B-Exact, fetched by scripts/download.sh).
# A retrained checkpoint is used the same way: point a submission.json at its directory.
#
# The paper uses L1-Max for maximum budgets and L1-Exact for exact lengths.
set -euo pipefail
cd "$(dirname "$0")/.."
for m in L1-Qwen-1.5B-Max L1-Qwen-1.5B-Exact; do
  [ -s "data/downloads/$m/config.json" ] || { echo "missing data/downloads/$m (run scripts/download.sh)"; exit 1; }
done
mkdir -p outputs/l1
python3 - <<'PY'
import json
MAX = "{question}\n\nLet's think step by step and output the final answer within \\boxed{}. Think for maximum {budget} tokens."
EXACT = "{question}\n\nLet's think step by step and output the final answer within \\boxed{}. Think for {budget} tokens."
json.dump({"max": {"model": "data/downloads/L1-Qwen-1.5B-Max", "prompt": MAX},
           "exact": {"model": "data/downloads/L1-Qwen-1.5B-Exact", "prompt": EXACT}},
          open("outputs/l1/submission.json", "w"), indent=2)
print("wrote outputs/l1/submission.json")
PY
