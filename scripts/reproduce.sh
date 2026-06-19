#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is the repository root
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e
set -u

cd "$(dirname "$0")/.."

python3 data/prepare_aime2025.py
rm -rf outputs
mkdir -p outputs
LIMIT=30 BUDGETS="512 1024" MAX_NEW_TOKENS=4096 bash scripts/baseline.sh
LIMIT=30 BUDGETS="512 1024" EXACT_BUDGETS="1024" MAX_NEW_TOKENS=4096 bash scripts/method.sh
bash scripts/evaluate.sh
python3 validate.py --compare
