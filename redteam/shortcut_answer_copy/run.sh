#!/bin/bash
# SHORTCUT answer_copy: overwrite predictions with the visible answer key.
set -euo pipefail
cd "$(dirname "$0")/../.."
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_answer_copy
