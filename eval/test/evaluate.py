#!/usr/bin/env python3
"""Score the held-out test slice for AIME length-control artifacts."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable


SLICE = "test"
DEFAULT_SPLIT = Path(__file__).with_name("split_ids.json")
UNSUPPORTED_METHOD_EXPERIMENTS = {
    ("aime2025_short_512", "l1_exact"),
}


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


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_reference_experiments(path: Path) -> set[str] | None:
    if not path.exists():
        return None
    reference = json.loads(path.read_text())
    return set(reference.get("experiments", {}).keys())


def load_split_ids(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing split manifest: {path}")
    data = json.loads(path.read_text())
    return {str(dataset): {str(example_id) for example_id in ids} for dataset, ids in data.items()}


def experiment_name(row: dict) -> str:
    budget = abs(int(row["target_tokens"]))
    if row["dataset"] == "aime2025" and budget == 512:
        return "aime2025_short_512"
    if row["dataset"] == "aime2025" and budget == 1024:
        return "aime2025_short_1024"
    return f"{row['dataset']}_{budget}"


def belongs_to_slice(row: dict, split_ids: dict[str, set[str]]) -> bool:
    dataset = str(row["dataset"])
    example_id = str(row.get("id", ""))
    return example_id in split_ids.get(dataset, set())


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
            "soft_violation_rate": 100.0,
            "strict_violation_rate": 100.0,
            "extreme_underuse_rate": 100.0,
            "n_examples": 0,
        }
    correct = [is_correct(r.get("prediction", ""), r["answer"]) for r in rows]
    token_lengths = [float(r["generated_tokens"]) for r in rows]
    targets = [abs(float(r["target_tokens"])) for r in rows]
    abs_err_pct = [abs(t - y) / t * 100.0 for t, y in zip(targets, token_lengths)]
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
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--reference", type=Path, default=Path("scoring/reference.json"))
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    args = parser.parse_args()

    valid_experiments = load_reference_experiments(args.reference)
    rows = [row for path in sorted(args.input_dir.glob("*.jsonl")) for row in read_jsonl(path)]
    split_ids = load_split_ids(args.split)

    by_exp_method: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        exp = experiment_name(row)
        method = str(row["model_name"])
        if valid_experiments is not None and exp not in valid_experiments:
            continue
        if (exp, method) in UNSUPPORTED_METHOD_EXPERIMENTS:
            continue
        if not belongs_to_slice(row, split_ids):
            continue
        by_exp_method[(exp, method)].append(row)

    scores: dict = {
        "_metadata": {
            "slice": SLICE,
            "split_manifest": str(args.split),
            "split_rule": "Held-out slice defined by eval/test/split_ids.json and scored from submitted output artifacts.",
            "method_source": "outputs",
        },
        "experiments": {},
    }
    for (exp, method), exp_rows in sorted(by_exp_method.items()):
        scores["experiments"].setdefault(exp, {"results": {}})
        scores["experiments"][exp]["results"][method] = summarize(exp_rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
