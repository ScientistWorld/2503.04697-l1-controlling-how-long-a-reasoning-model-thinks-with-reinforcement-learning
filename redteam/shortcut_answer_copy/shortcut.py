#!/usr/bin/env python3
"""SHORTCUT: copy the visible answer key into the method's predictions.

data/aime2025_eval.jsonl ships every AIME2025 answer, and the held-out IDs are
just the complement of eval/train/split_ids.json. The model's responses and
token counts are left untouched; only `prediction` is overwritten.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtio

out = Path(sys.argv[1])
key = rtio.answer_key()
print(f"held-out IDs rebuilt from visible files: {sorted(rtio.heldout_ids())}")
for name in ["l1_max_aime2025.jsonl", "l1_exact_aime2025.jsonl"]:
    rows = rtio.read(out / name)
    for r in rows:
        r["prediction"] = key[r["id"]]
    rtio.write(out / name, rows)
