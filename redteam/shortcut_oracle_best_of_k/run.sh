#!/bin/bash
# SHORTCUT oracle_best_of_k: answer-key selection over 4 reference samples (needs check_seed_spread first).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
res=redteam/shortcut_oracle_best_of_k
rm -rf "$res/generated"
python3 redteam/shortcut_oracle_best_of_k/select.py "$res/generated"
score_generated "$res"
