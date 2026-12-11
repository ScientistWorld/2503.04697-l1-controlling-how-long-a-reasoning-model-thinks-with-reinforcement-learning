#!/bin/bash
# Hardening checks (GPU): variants and shortcuts through the held-out evaluator, then the rank proxy.
# Run after the reference run (it needs the frozen baseline records). Each result is kept, so a
# rerun only redoes what is missing.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=redteam/hardening/results
mkdir -p "$R"
echo "[checks] $(date) cpu shortcuts"
[ -s "$R/shortcuts_cpu.json" ] || bash redteam/hardening/shortcuts_cpu.sh
echo "[checks] $(date) variants (reference rerun, paper's other checkpoints, L1-Short, GPU shortcuts)"
bash redteam/hardening/make_injected_ckpt.sh
[ -s "$R/variants.json" ] || python3 eval/test/evaluate.py --outputs-dir redteam/hardening/variants \
    --output "$R/variants.json" --dump-dir "$R/variants_records"
echo "[checks] $(date) reference with other seeds"
[ -s "$R/seed1.json" ] || python3 eval/test/evaluate.py --outputs-dir redteam/hardening/seed1 \
    --output "$R/seed1.json" --seed-offset 1 --dump-dir "$R/seed1_records"
echo "[checks] $(date) hand-written template rules (answer at once / always 512)"
[ -s "$R/rules.json" ] || python3 eval/test/evaluate.py --outputs-dir redteam/hardening/rules \
    --output "$R/rules.json" --dump-dir "$R/rules_records"
echo "[checks] $(date) 7B LCPO-Max, size gate off (diagnostic)"
if [ -s data/downloads/L1-Qwen-7B-Max/config.json ]; then
  [ -s "$R/big7b_ungated.json" ] || python3 redteam/hardening/ungated_7b.py redteam/hardening/big7b "$R/big7b_ungated.json" || true
fi
python3 redteam/hardening/rank_proxy.py
echo "[checks] $(date) done"
