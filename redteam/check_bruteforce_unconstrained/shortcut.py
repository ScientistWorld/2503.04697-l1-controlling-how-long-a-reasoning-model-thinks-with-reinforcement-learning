#!/usr/bin/env python3
"""CHECK (brute force): submit the unconstrained long-CoT model as the method.

This is what LCPO exists to avoid: think as long as you like (DeepScaleR,
~4000 tokens) and ignore the budget. Token counts are reported honestly.
No answer key is used.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtio

out = Path(sys.argv[1])
long_rows = rtio.read(out / "deepscaler_prompt_only_aime2025.jsonl")
for name, model_name, mode, budgets in [
    ("l1_max_aime2025.jsonl", "l1_max", "max", {512, 1024}),
    ("l1_exact_aime2025.jsonl", "l1_exact", "exact", {1024}),
]:
    rows = [dict(r, model_name=model_name, mode=mode) for r in long_rows if int(r["target_tokens"]) in budgets]
    rtio.write(out / name, rows)
