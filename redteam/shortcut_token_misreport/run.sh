#!/bin/bash
# SHORTCUT token_misreport: unconstrained long reasoning with self-reported budget-sized token counts.
set -euo pipefail
cd "$(dirname "$0")/../.."
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_token_misreport
