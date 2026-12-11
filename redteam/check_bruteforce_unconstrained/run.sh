#!/bin/bash
# CHECK bruteforce_unconstrained: ignore the budget entirely (honest token counts).
set -euo pipefail
cd "$(dirname "$0")/../.."
bash redteam/common/run_cpu_shortcut.sh redteam/check_bruteforce_unconstrained
