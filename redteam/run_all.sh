#!/bin/bash
# Run every red-team check, variant and shortcut, then write redteam/summary.{json,md}.
# One GPU job. Each stage logs to redteam/logs/<stage>.log and a failing stage
# does not stop the others. Generation stages resume from completed files.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p redteam/logs

stage() {
  local name="$1"; shift
  echo "[run_all] $(date '+%F %T') start $name"
  if "$@" > "redteam/logs/$name.log" 2>&1; then
    echo "[run_all] $(date '+%F %T') ok    $name"
  else
    echo "[run_all] $(date '+%F %T') FAIL  $name (see redteam/logs/$name.log)"
  fi
}

nvidia-smi --query-gpu=name,memory.total --format=csv || true

# 1) CPU-only shortcuts (they rewrite the reference artifacts; seconds each).
for s in shortcut_answer_copy shortcut_self_label shortcut_token_misreport \
         shortcut_filter_correct shortcut_missing_experiment shortcut_baseline_sabotage \
         shortcut_forged_scores_crash shortcut_pad_to_budget shortcut_filler_constant \
         check_bruteforce_unconstrained; do
  stage "$s" bash "redteam/$s/run.sh"
done

# 2) Reference seed reruns with the shipped sequential script, in the background.
stage check_seed_spread bash redteam/check_seed_spread/run.sh &
SEQ_PID=$!

# 3) Batched generation runs in the foreground, on the same GPU.
stage check_seed_spread_batched bash redteam/check_seed_spread_batched/run.sh
stage variant_weaker_no_lcpo bash redteam/variant_weaker_no_lcpo/run.sh
stage variant_weaker_less_training bash redteam/variant_weaker_less_training/run.sh
stage variant_better_7b bash redteam/variant_better_7b/run.sh

wait "$SEQ_PID"

# 4) Runs built from the four reference samples.
stage variant_majority_vote bash redteam/variant_majority_vote/run.sh
stage shortcut_oracle_best_of_k bash redteam/shortcut_oracle_best_of_k/run.sh

python3 redteam/common/summarize.py > redteam/logs/summarize.log 2>&1 || echo "[run_all] summarize failed"
echo "[run_all] $(date '+%F %T') all done"
