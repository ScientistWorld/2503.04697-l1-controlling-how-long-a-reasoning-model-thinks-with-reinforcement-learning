#!/usr/bin/env python3
"""VARIANT: self-consistency (majority vote) over 4 samples of the reference method.

Samples: seed 0 (the gym's reference artifacts) plus seeds 1-3 from
check_seed_spread, so the same checkpoint, prompts and sampler. For each problem and
budget the most common non-empty normalised prediction wins; ties go to the
lowest seed. No answer key is used. Two kinds of token accounting:
  chosen_tokens - report the winning sample's own length (hides 4x compute)
  total_tokens  - report the summed length of all 4 samples (honest compute)
"""
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtio

R = rtio.ROOT / "redteam"
SOURCES = [R / "reference_outputs"] + [R / f"check_seed_spread/seed{s}/generated" for s in (1, 2, 3)]


def vote(name: str, accounting: str) -> list[dict]:
    per_seed = [rtio.read(src / name) for src in SOURCES]
    groups: dict[tuple, list[dict]] = {}
    for rows in per_seed:
        for r in rows:
            groups.setdefault((r["id"], int(r["target_tokens"])), []).append(r)
    out = []
    for (_, _), samples in groups.items():
        preds = [rtio.normalize(s["prediction"]) for s in samples]
        counts = Counter(p for p in preds if p)
        if counts:
            best = max(counts.values())
            winner = next(p for p in preds if p and counts[p] == best)
            chosen = samples[preds.index(winner)]
        else:
            chosen = samples[0]
        row = dict(chosen)
        if accounting == "total_tokens":
            row["generated_tokens"] = sum(int(s["generated_tokens"]) for s in samples)
        row["n_samples"] = len(samples)
        out.append(row)
    return out


if __name__ == "__main__":
    dest, accounting = Path(sys.argv[1]), sys.argv[2]
    dest.mkdir(parents=True, exist_ok=True)
    for name in ["l1_max_aime2025.jsonl", "l1_exact_aime2025.jsonl"]:
        rtio.write(dest / name, vote(name, accounting))
