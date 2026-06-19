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

mkdir -p outputs

RUN_PROMPT_ONLY=0 RUN_S1=1 LIMIT=30 BUDGETS="512 1024" bash scripts/baseline.sh

python3 validate.py --compare
