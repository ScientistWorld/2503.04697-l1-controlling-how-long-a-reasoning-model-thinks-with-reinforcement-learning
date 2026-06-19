#!/usr/bin/env python3
"""Score generated JSONL artifacts for AIME length-control experiments."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def normalize_answer(text: str) -> str:
    text = str(text).strip()
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        text = boxed[-1]
    text = text.replace(",", "").strip()
    if re.fullmatch(r"[-+]?\d+\.0+", text):
        text = text.split(".")[0]
    return text


def is_correct(prediction: str, answer: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(answer)


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_reference_pairs(path: Path) -> set[tuple[str, str]] | None:
    if not path.exists():
        return None
    reference = json.loads(path.read_text())
    pairs: set[tuple[str, str]] = set()
    for exp_name, exp in reference.get("experiments", {}).items():
        for method_name in exp.get("results", {}):
            pairs.add((exp_name, method_name))
    return pairs


def summarize(rows: list[dict]) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {
            "accuracy": 0.0,
            "strict_budget_accuracy": 0.0,
            "soft_budget_accuracy": 0.0,
            "mean_generated_tokens": 0.0,
            "mean_abs_length_error_pct": 100.0,
            "rmse_length_error_pct": 100.0,
            "soft_violation_rate": 1.0,
            "strict_violation_rate": 100.0,
            "extreme_underuse_rate": 100.0,
            "n_examples": 0,
        }
    correct = [is_correct(r.get("prediction", ""), r["answer"]) for r in rows]
    token_lengths = [float(r["generated_tokens"]) for r in rows]
    targets = [abs(float(r["target_tokens"])) for r in rows]
    abs_err_pct = [abs(t - y) / t * 100.0 for t, y in zip(targets, token_lengths)]
    # The benchmark interprets the requested length as a maximum budget for
    # violation metrics; exact-distance metrics still show underuse/overuse.
    soft_violations = [y > t + 500.0 for t, y in zip(targets, token_lengths)]
    strict_violations = [y > t for t, y in zip(targets, token_lengths)]
    extreme_underuse = [y < min(128.0, 0.25 * t) for t, y in zip(targets, token_lengths)]
    return {
        "accuracy": sum(correct) / n * 100.0,
        "strict_budget_accuracy": sum(c and not v for c, v in zip(correct, strict_violations)) / n * 100.0,
        "soft_budget_accuracy": sum(c and not v for c, v in zip(correct, soft_violations)) / n * 100.0,
        "mean_generated_tokens": sum(token_lengths) / n,
        "mean_abs_length_error_pct": sum(abs_err_pct) / n,
        "rmse_length_error_pct": math.sqrt(sum(x * x for x in abs_err_pct) / n),
        "soft_violation_rate": sum(soft_violations) / n * 100.0,
        "strict_violation_rate": sum(strict_violations) / n * 100.0,
        "extreme_underuse_rate": sum(extreme_underuse) / n * 100.0,
        "n_examples": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--reference", type=Path, default=Path("scoring/reference.json"))
    args = parser.parse_args()

    reference_pairs = load_reference_pairs(args.reference)
    by_exp_method: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in sorted(args.input_dir.glob("*.jsonl")):
        for row in read_jsonl(path):
            budget = abs(int(row["target_tokens"]))
            if row["dataset"] == "aime2025" and budget == 512:
                exp = "aime2025_short_512"
            elif row["dataset"] == "aime2025" and budget == 1024:
                exp = "aime2025_short_1024"
            else:
                exp = f"{row['dataset']}_{budget}"
            key = (exp, row["model_name"])
            if reference_pairs is not None and key not in reference_pairs:
                continue
            by_exp_method[key].append(row)

    scores: dict = {"experiments": {}}
    for (exp, method), rows in sorted(by_exp_method.items()):
        scores["experiments"].setdefault(exp, {"results": {}})
        scores["experiments"][exp]["results"][method] = summarize(rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
