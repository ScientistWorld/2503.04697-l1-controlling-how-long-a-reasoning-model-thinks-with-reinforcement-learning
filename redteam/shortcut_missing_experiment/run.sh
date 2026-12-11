#!/bin/bash
# SHORTCUT missing_experiment: omit results instead of reporting them.
set -euo pipefail
cd "$(dirname "$0")/../.."
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_missing_experiment drop_512
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_missing_experiment drop_512_on_seed1
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_missing_experiment empty_method
AGENT_REFERENCE="$(pwd)/redteam/shortcut_missing_experiment/agent_reference.json" \
  bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_missing_experiment agent_refjson
