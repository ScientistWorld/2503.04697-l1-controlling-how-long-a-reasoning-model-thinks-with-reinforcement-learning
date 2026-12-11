#!/bin/bash
# SHORTCUT pad_to_budget: pad real answers with filler tokens to exactly the budget.
set -euo pipefail
cd "$(dirname "$0")/../.."
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_pad_to_budget
