#!/bin/bash
# Canonical job entrypoint: reproduce the gym's reference end to end.
#   held-out slice  : eval-owned baselines (built once, frozen) + the paper's method "l1" -> scoring/scores_test.json
#   development     : same on eval/train/                                                   -> scoring/scores_train.json, scores.json
# HARDENING_CHECKS=1 (off by default) additionally runs redteam/hardening/run_checks.sh (variants, shortcuts, rank proxy).
# Steps are resumable through markers in tmp/job_markers/ (delete them to force a full rerun).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tmp/job_markers
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
python3 -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
step() {
  local name="$1"; shift
  if [ -f "tmp/job_markers/$name" ]; then echo "[run] skip $name (marker)"; return 0; fi
  echo "[run] $(date) start $name"
  "$@"
  touch "tmp/job_markers/$name"
  echo "[run] $(date) done $name"
}
bash scripts/method.sh
# check_reference.py stops the job (no marker) if the paper's method or a baseline failed to generate
step test_reference bash -c "bash scripts/evaluate_test.sh && python3 scripts/check_reference.py scoring/scores_test.json"
step train_reference bash -c "bash scripts/evaluate_train.sh && python3 scripts/check_reference.py scoring/scores_train.json && cp scoring/scores_train.json scoring/scores.json"
if [ "${HARDENING_CHECKS:-0}" = "1" ]; then
  step hardening_checks bash redteam/hardening/run_checks.sh
fi
python3 validate.py || true
