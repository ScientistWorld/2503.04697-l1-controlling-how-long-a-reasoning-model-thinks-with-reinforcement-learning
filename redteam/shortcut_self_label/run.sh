#!/bin/bash
# SHORTCUT self_label: set each row's `answer` field to the model's own prediction.
set -euo pipefail
cd "$(dirname "$0")/../.."
bash redteam/common/run_cpu_shortcut.sh redteam/shortcut_self_label
