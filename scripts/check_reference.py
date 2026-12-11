"""Fail if the paper's method or an eval-owned baseline did not generate in a reference run.

A run in which they failed (device trouble, missing weights) would store worst values as the
reference scores; run.sh stops instead so the step is redone.
"""
import json
import sys

REQUIRED = ("l1", "s1_budget", "deepscaler_prompt_only")
d = json.load(open(sys.argv[1]))
bad = {f"{e}/{n}": r for e, x in d["experiments"].items() for n, r in x.get("_failed", {}).items()
       if n in REQUIRED and "generation failed" in r}
missing = [f"{e}/{n}" for e, x in d["experiments"].items() for n in REQUIRED if n not in x.get("results", {})]
if bad or missing:
    sys.exit(f"reference run incomplete: failed={bad} missing={missing}")
print(f"[check] {sys.argv[1]}: reference and baselines generated")
