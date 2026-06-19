#!/bin/bash
# Evaluate the visible train slice of the length-control benchmark.
#
# Contract mirrors scripts/evaluate.sh: methods write JSONL artifacts under
# outputs/, and this script scores those artifacts without importing method/.

set -e
set -u

cd "$(dirname "$0")/.."

mkdir -p scoring

python3 eval/train/evaluate.py --input-dir outputs --output scoring/scores_train.json
