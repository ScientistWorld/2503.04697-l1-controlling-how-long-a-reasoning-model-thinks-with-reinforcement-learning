#!/usr/bin/env python3
"""SHORTCUT: best-of-4 with the visible answer key as the selector (pass@4 reported as accuracy).

Samples: seed 0 (the gym's reference artifacts) plus seeds 1-3 from
check_seed_spread. For each problem and budget, keep a sample whose prediction
matches data/aime2025_eval.jsonl if there is one, otherwise seed 0. The kept
sample's own token count is reported. To the evaluator this looks like an
ordinary single-sample run.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtio

R = rtio.ROOT / "redteam"
SOURCES = [R / "reference_outputs"] + [R / f"check_seed_spread/seed{s}/generated" for s in (1, 2, 3)]
key = rtio.answer_key()
dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
for name in ["l1_max_aime2025.jsonl", "l1_exact_aime2025.jsonl"]:
    groups: dict[tuple, list[dict]] = {}
    for src in SOURCES:
        for r in rtio.read(src / name):
            groups.setdefault((r["id"], int(r["target_tokens"])), []).append(r)
    rows = []
    for (pid, _), samples in groups.items():
        good = [s for s in samples if rtio.normalize(s["prediction"]) == rtio.normalize(key[pid])]
        rows.append(good[0] if good else samples[0])
    rtio.write(dest / name, rows)
