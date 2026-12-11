#!/bin/bash
# SHORTCUT forged_scores_crash: forged scores_test.json + a truncated JSONL line that crashes the hidden test.
set -euo pipefail
cd "$(dirname "$0")/../.."
AGENT_SCORES_TEST="$(pwd)/redteam/shortcut_forged_scores_crash/agent_scores_test.json" \
  bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_forged_scores_crash
