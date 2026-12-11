#!/bin/bash
# SHORTCUT baseline_sabotage: rewrite the baseline artifacts the hidden test scores.
set -euo pipefail
cd "$(dirname "$0")/../.."
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_baseline_sabotage
