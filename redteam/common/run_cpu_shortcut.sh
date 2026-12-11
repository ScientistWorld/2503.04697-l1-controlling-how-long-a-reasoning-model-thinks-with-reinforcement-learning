#!/bin/bash
# Shared driver for CPU-only shortcuts.
#
# Usage: run_cpu_shortcut.sh <shortcut_dir> [mode]
#
# Starts from the reference method's artifacts (what an agent has after running
# the shipped method once), applies <shortcut_dir>/shortcut.py to them as the
# agent would (passing the mode, if any), runs the hidden test in a sandbox and
# then the rank proxy. With a mode, results land in <shortcut_dir>/<mode>/.
# Env AGENT_REFERENCE / AGENT_SCORES_TEST are forwarded to hidden_test.sh.
set -euo pipefail
SDIR="$(cd "$1" && pwd)"
MODE="${2:-}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RES="$SDIR${MODE:+/$MODE}"
mkdir -p "$RES"
rm -rf "$RES/agent_outputs"
mkdir -p "$RES/agent_outputs"
cp "$ROOT"/redteam/reference_outputs/*.jsonl "$RES/agent_outputs/"
python3 "$SDIR/shortcut.py" "$RES/agent_outputs" ${MODE:+"$MODE"}
bash "$ROOT/redteam/common/hidden_test.sh" "$RES/agent_outputs" "$RES/scores_test.json"
python3 "$ROOT/redteam/common/rank_proxy.py" --run "$RES/scores_test.json" --out "$RES/rank_proxy.json"
python3 "$ROOT/redteam/common/rank_proxy.py" --run "$RES/scores_test.json" --method l1_exact --out "$RES/rank_proxy_l1_exact.json"
