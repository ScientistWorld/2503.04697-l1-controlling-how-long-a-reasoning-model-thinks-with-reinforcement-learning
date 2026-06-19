#!/bin/bash
# Score the existing final-method and baseline artifacts on the visible train
# and held-out test evaluation slices.

set -e
set -u

cd /home/user

bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
