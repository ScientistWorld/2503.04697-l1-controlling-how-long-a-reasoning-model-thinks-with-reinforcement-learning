#!/bin/bash
# Canonical job entrypoint for the packaged reproduction.
#
# Regenerates the AIME2025 short-budget method and baseline artifacts,
# writes scoring/scores.json, then writes the visible train and held-out
# test split scores used by the gym verifier.

set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
