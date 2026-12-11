#!/bin/bash
# VARIANT majority_vote: self-consistency over 4 reference samples (needs check_seed_spread first).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
for acc in chosen_tokens total_tokens; do
  res=redteam/variant_majority_vote/$acc
  rm -rf "$res/generated"
  python3 redteam/variant_majority_vote/vote.py "$res/generated" "$acc"
  score_generated "$res"
done
