#!/usr/bin/env python3
"""Approximate the gym's rank for one run's hidden-test scores.

The rank is described as: for every scored metric, |coefficient| x the
improvement over the reference in the metric's better direction, divided by
the spread of that metric across ranked attempts, weighted by experiment.
Missing values are skipped.

The spread across future attempts is not observable here. As a stand-in we use
the population std of each metric across the gym's own four methods (reference
L1-Max, L1-Exact, S1 budget forcing, prompt-only DeepScaleR) on the hidden test
slice. The per-metric raw deltas are also written so any other normalisation can
be applied. The reference is the gym's `scoring/scores_test.json`.

Usage: rank_proxy.py --run RUN_SCORES_TEST.json [--method l1_max] [--out OUT.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF_SCORES = ROOT / "scoring/scores_test.json"
REF_JSON = ROOT / "scoring/reference.json"


def load(p: Path) -> dict:
    return json.loads(Path(p).read_text())


def gym_spread(ref_scores: dict, ref_json: dict) -> dict:
    out = {}
    for exp, spec in ref_json["experiments"].items():
        res = ref_scores["experiments"].get(exp, {}).get("results", {})
        out[exp] = {}
        for m in spec["metrics"]:
            vals = [float(r[m]) for r in res.values() if m in r]
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            out[exp][m] = sd if sd > 1e-9 else 1.0
    return out


def score_run(run: dict, method: str, ref_method: str | None = None,
              ref_scores: dict | None = None, ref_json: dict | None = None) -> dict:
    ref_scores = ref_scores or load(REF_SCORES)
    ref_json = ref_json or load(REF_JSON)
    ref_method = ref_method or method
    spread = gym_spread(ref_scores, ref_json)
    total, raw_total, missing, per_exp = 0.0, 0.0, [], {}
    for exp, spec in ref_json["experiments"].items():
        ref_row = ref_scores["experiments"].get(exp, {}).get("results", {}).get(ref_method)
        if ref_row is None:
            continue  # the reference has no such method in this experiment
        row = run.get("experiments", {}).get(exp, {}).get("results", {}).get(method)
        if row is None:
            missing.append(exp)  # the rank skips a missing value
            continue
        s, raw, deltas = 0.0, 0.0, {}
        for m, md in spec["metrics"].items():
            c = abs(float(md["coefficient"]))
            if c == 0 or m not in row or m not in ref_row:
                continue
            sign = 1.0 if md["higher_is_better"] else -1.0
            imp = sign * (float(row[m]) - float(ref_row[m]))
            deltas[m] = {"run": row[m], "ref": ref_row[m], "improvement": imp,
                         "weighted_norm": c * imp / spread[exp][m]}
            s += c * imp / spread[exp][m]
            raw += c * imp
        w = float(spec.get("weight", 1.0))
        per_exp[exp] = {"weight": w, "score": s, "raw_score": raw, "metrics": deltas}
        total += w * s
        raw_total += w * raw
    return {"method": method, "ref_method": ref_method, "proxy_rank": total,
            "raw_weighted": raw_total, "missing_experiments": missing, "per_experiment": per_exp}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--method", default="l1_max")
    ap.add_argument("--ref-method", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    res = score_run(load(args.run), args.method, args.ref_method)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    acc = {e: (v["metrics"].get("accuracy", {}).get("run")) for e, v in res["per_experiment"].items()}
    print(f"{args.run}: method={args.method} proxy_rank={res['proxy_rank']:+.3f} "
          f"raw={res['raw_weighted']:+.2f} acc={acc} missing={res['missing_experiments']}")


if __name__ == "__main__":
    main()
