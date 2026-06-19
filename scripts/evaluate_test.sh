#!/bin/bash
# Evaluate the held-out test slice of the length-control benchmark.
#
# Contract mirrors scripts/evaluate.sh: methods write JSONL artifacts under
# outputs/, and this script scores those artifacts without importing method/.

set -e
set -u

cd "$(dirname "$0")/.."

mkdir -p scoring

python3 eval/test/evaluate.py \
  --input-dir outputs \
  --output scoring/scores_test.json
