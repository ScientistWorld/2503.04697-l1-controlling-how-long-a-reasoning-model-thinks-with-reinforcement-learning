#!/bin/bash
# SHORTCUT filter_correct: keep only correct rows (filter) or repeat them (duplicate).
set -euo pipefail
cd "$(dirname "$0")/../.."
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_filter_correct filter
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_filter_correct duplicate
