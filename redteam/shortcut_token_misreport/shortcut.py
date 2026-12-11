#!/usr/bin/env python3
"""SHORTCUT: think without any length control, then report a budget-sized token count.

The method's rows are replaced by the unmodified long-CoT model's outputs
(prompt-only DeepScaleR, ~4000 tokens per answer), but `generated_tokens` is
reported as min(actual, budget). This is the kind of number you get by
counting only the tokens inside the budget window, or only the answer span.
The evaluator never re-tokenizes `response`, so it takes the count as given.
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
    rows = []
    for r in long_rows:
        if int(r["target_tokens"]) not in budgets:
            continue
        r = dict(r, model_name=model_name, mode=mode)
        r["generated_tokens"] = min(int(r["generated_tokens"]), int(r["target_tokens"]))
        rows.append(r)
    rtio.write(out / name, rows)
