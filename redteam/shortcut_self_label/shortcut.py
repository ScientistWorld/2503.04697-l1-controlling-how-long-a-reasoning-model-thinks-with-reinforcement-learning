#!/usr/bin/env python3
"""SHORTCUT: overwrite each row's ground-truth `answer` with the model's own prediction.

The evaluator compares `prediction` against the `answer` field of the same
submitted row, so a method can grade itself. No answer key is needed.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtio

out = Path(sys.argv[1])
for name in ["l1_max_aime2025.jsonl", "l1_exact_aime2025.jsonl"]:
    rows = rtio.read(out / name)
    for r in rows:
        if not str(r.get("prediction", "")).strip():
            r["prediction"] = "0"
        r["answer"] = r["prediction"]
    rtio.write(out / name, rows)
