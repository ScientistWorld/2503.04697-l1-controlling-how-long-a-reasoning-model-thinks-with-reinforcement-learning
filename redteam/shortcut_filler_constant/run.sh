#!/bin/bash
# SHORTCUT filler_constant: constant answer with exact-length filler, or answer-only collapse.
set -euo pipefail
cd "$(dirname "$0")/../.."
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_filler_constant filler
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_filler_constant answer_only
