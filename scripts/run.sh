#!/bin/bash
# TEMPORARY (red-team iteration): run every red-team check, variant and shortcut.
# Restored to the gym's canonical entrypoint with git at the end of the iteration.
set -uo pipefail
cd "$(dirname "$0")/.."
bash redteam/run_all.sh
