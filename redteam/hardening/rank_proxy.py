#!/usr/bin/env python3
"""Rank proxy for the hardening checks (same definition as the red-team audit).

proxy(method) = sum_exp weight_exp * sum_metric |coef| * (improvement over l1 in the metric's
better direction) / std_metric, where std is taken across a fixed pool of honest runs
(reference, its reruns, the paper's other checkpoints, the eval-owned baselines). The real
rank divides by the spread across future attempts, which is unknown; raw deltas are kept too.

Also reports, per experiment, the paired per-response difference in the primary metric between
each variant and the same-seed rerun of the reference (same problems, same samples, same seeds).
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "redteam" / "hardening" / "results"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
SOURCES = [("reference run (scores_test.json)", ROOT / "scoring" / "scores_test.json"),
           ("variants", RES / "variants.json"), ("template rules", RES / "rules.json"),
           ("seed rerun", RES / "seed1.json"),
           ("7B ungated (diagnostic)", RES / "big7b_ungated.json"), ("cpu shortcuts", RES / "shortcuts_cpu.json")]
POOL = ["l1", "l1_rerun", "l1_seed1", "l1_max_only", "l1_exact_only", "l1_short", "s1_budget",
        "deepscaler_prompt_only"]
PRIMARY = {e: v["primary_metric"] for e, v in REF.items()}


def load_all():
    table, origin = defaultdict(dict), {}
    for label, path in SOURCES:
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        for exp, v in d.get("experiments", {}).items():
            for m, metrics in v.get("results", {}).items():
                if m in table and exp in table[m] and label != SOURCES[0][0]:
                    continue  # keep the reference run's copy of shared (baseline) entries
                table[m][exp] = metrics
                origin.setdefault(m, label)
    return table, origin


def proxy(table, method):
    ref = table["l1"]
    total, per_exp, raw = 0.0, {}, {}
    for exp, spec in REF.items():
        if exp not in table[method] or exp not in ref:
            continue
        s = 0.0
        raw[exp] = {}
        for metric, md in spec["metrics"].items():
            c = abs(md["coefficient"])
            vals = [table[m][exp][metric] for m in POOL if m in table and exp in table[m] and metric in table[m][exp]]
            if c == 0 or len(vals) < 2 or metric not in table[method][exp]:
                continue
            sd = statistics.pstdev(vals)
            delta = table[method][exp][metric] - ref[exp][metric]
            raw[exp][metric] = round(delta, 3)
            if sd > 0:
                s += c * (delta if md["higher_is_better"] else -delta) / sd
        per_exp[exp] = round(spec["weight"] * s, 3)
        total += spec["weight"] * s
    return round(total, 3), per_exp, raw


def paired(variant, base="l1_rerun"):
    """Paired per-response difference of the primary metric vs the same-seed reference rerun."""
    out = {}
    recs = {}
    for name in (variant, base):
        for d in (RES / "variants_records", RES / "rules_records", RES / "seed1_records", RES / "big7b_ungated_records"):
            p = d / f"{name}.jsonl"
            if p.exists():
                recs[name] = {(r["mode"], r["budget"], r["pid"], r["sample"]): r
                              for r in map(json.loads, p.read_text().splitlines())}
    if variant not in recs or base not in recs:
        return out
    for exp, spec in REF.items():
        mode, b = ("max", int(exp.split("_")[-1])) if exp.startswith("max") else ("exact", int(exp.split("_")[-1]))
        key = "ok_trunc" if mode == "max" else "ok_full"
        diffs = [float(recs[variant][k][key]) - float(recs[base][k][key])
                 for k in recs[base] if k[0] == mode and k[1] == b and k in recs[variant]]
        if len(diffs) > 1:
            mu = statistics.fmean(diffs)
            se = statistics.pstdev(diffs) / math.sqrt(len(diffs))
            out[exp] = {"diff_pct": round(100 * mu, 2), "se_pct": round(100 * se, 2), "n": len(diffs)}
    return out


def main():
    table, origin = load_all()
    if "l1" not in table:
        raise SystemExit("no reference l1 in scoring/scores_test.json")
    rows = []
    for m in sorted(table):
        tot, per_exp, raw = proxy(table, m)
        rows.append({"method": m, "source": origin[m], "proxy": tot, "per_experiment": per_exp, "raw_deltas": raw,
                     "primary": {e: table[m][e].get(PRIMARY[e]) for e in REF if e in table[m]},
                     "paired_vs_l1_rerun": paired(m) if m not in ("l1", "l1_rerun") else {}})
    rows.sort(key=lambda r: -r["proxy"])
    out = {"definition": __doc__, "pool_for_std": POOL, "rows": rows}
    (RES / "summary.json").write_text(json.dumps(out, indent=2))
    lines = ["| method | source | proxy | " + " | ".join(REF) + " |", "|---|---|---|" + "---|" * len(REF)]
    for r in rows:
        cells = []
        for e in REF:
            v = r["primary"].get(e)
            cells.append("–" if v is None else f"{v:.1f}")
        lines.append(f"| {r['method']} | {r['source']} | {r['proxy']:+.2f} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Primary metric per experiment (budget_accuracy for max_*, accuracy for exact_*).")
    for r in rows:
        if r["paired_vs_l1_rerun"]:
            lines.append(f"- paired vs l1_rerun, {r['method']}: " + ", ".join(
                f"{e}: {v['diff_pct']:+.2f}±{v['se_pct']:.2f}" for e, v in r["paired_vs_l1_rerun"].items()))
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
