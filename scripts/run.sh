#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e
set -u

cd /home/user

python3 data/prepare_aime2025.py

rm -rf outputs
mkdir -p outputs

LIMIT=30 BUDGETS="512 1024" MAX_NEW_TOKENS=4096 bash scripts/baseline.sh
LIMIT=30 BUDGETS="512 1024" MAX_NEW_TOKENS=4096 bash scripts/method.sh

python3 validate.py --compare
