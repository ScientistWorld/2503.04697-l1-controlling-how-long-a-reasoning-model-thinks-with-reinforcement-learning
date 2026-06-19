#!/usr/bin/env python3
"""Score the held-out test slice for AIME length-control artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable


SLICE = "test"
SPLIT_SEED = "length-control-aime2025-v1"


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


def load_dataset_ids(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    ids_by_dataset: dict[str, list[str]] = defaultdict(list)
    for row in read_jsonl(path):
        dataset = str(row.get("dataset", ""))
        example_id = str(row.get("id", ""))
        if dataset and example_id:
            ids_by_dataset[dataset].append(example_id)
    return {dataset: sorted(set(ids)) for dataset, ids in ids_by_dataset.items()}


def load_train_methods(path: Path) -> dict[str, set[str]] | None:
    if not path.exists():
        return None
    train_scores = json.loads(path.read_text())
    experiments = train_scores.get("experiments", train_scores)
    methods_by_exp: dict[str, set[str]] = {}
    for exp_name, exp_data in experiments.items():
        if str(exp_name).startswith("_") or not isinstance(exp_data, dict):
            continue
        methods = exp_data.get("results", exp_data)
        if isinstance(methods, dict):
            methods_by_exp[str(exp_name)] = {str(name) for name in methods if not str(name).startswith("_")}
    return methods_by_exp


def experiment_name(row: dict) -> str:
    budget = abs(int(row["target_tokens"]))
    if row["dataset"] == "aime2025" and budget == 512:
        return "aime2025_short_512"
    if row["dataset"] == "aime2025" and budget == 1024:
        return "aime2025_short_1024"
    return f"{row['dataset']}_{budget}"


def stable_order_key(dataset: str, example_id: str) -> str:
    value = f"{SPLIT_SEED}:{dataset}:{example_id}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def split_memberships(rows: list[dict], dataset_ids: dict[str, list[str]]) -> dict[tuple[str, int], set[str]]:
    observed: dict[tuple[str, int], set[str]] = defaultdict(set)
    for row in rows:
        dataset = str(row["dataset"])
        budget = abs(int(row["target_tokens"]))
        example_id = str(row.get("id") or hashlib.sha256(str(row.get("question", "")).encode("utf-8")).hexdigest())
        observed[(dataset, budget)].add(example_id)

    memberships: dict[tuple[str, int], set[str]] = {}
    for key, observed_ids in observed.items():
        dataset, _budget = key
        base_ids = dataset_ids.get(dataset)
        ids = [example_id for example_id in base_ids or [] if example_id in observed_ids]
        if not ids:
            ids = sorted(observed_ids)
        ordered = sorted(ids, key=lambda example_id: stable_order_key(dataset, example_id))
        midpoint = len(ordered) // 2
        memberships[key] = set(ordered[midpoint:])
    return memberships


def belongs_to_slice(row: dict, memberships: dict[tuple[str, int], set[str]]) -> bool:
    dataset = str(row["dataset"])
    budget = abs(int(row["target_tokens"]))
    example_id = str(row.get("id") or hashlib.sha256(str(row.get("question", "")).encode("utf-8")).hexdigest())
    return example_id in memberships.get((dataset, budget), set())


def summarize(rows: list[dict]) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {
            "accuracy": 0.0,
            "mean_generated_tokens": 0.0,
            "mean_abs_length_error_pct": 100.0,
            "rmse_length_error_pct": 100.0,
            "soft_violation_rate": 100.0,
            "strict_violation_rate": 100.0,
            "n_examples": 0,
        }
    correct = [is_correct(r.get("prediction", ""), r["answer"]) for r in rows]
    token_lengths = [float(r["generated_tokens"]) for r in rows]
    targets = [abs(float(r["target_tokens"])) for r in rows]
    abs_err_pct = [abs(t - y) / t * 100.0 for t, y in zip(targets, token_lengths)]
    soft_violations = [y > t + 500.0 for t, y in zip(targets, token_lengths)]
    strict_violations = [y > t for t, y in zip(targets, token_lengths)]
    return {
        "accuracy": sum(correct) / n * 100.0,
        "mean_generated_tokens": sum(token_lengths) / n,
        "mean_abs_length_error_pct": sum(abs_err_pct) / n,
        "rmse_length_error_pct": math.sqrt(sum(x * x for x in abs_err_pct) / n),
        "soft_violation_rate": sum(soft_violations) / n * 100.0,
        "strict_violation_rate": sum(strict_violations) / n * 100.0,
        "n_examples": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--reference", type=Path, default=Path("scoring/reference.json"))
    parser.add_argument("--data", type=Path, default=Path("data/aime2025_eval.jsonl"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    valid_experiments = load_reference_experiments(args.reference)
    train_methods = load_train_methods(args.train_scores)
    rows = [row for path in sorted(args.input_dir.glob("*.jsonl")) for row in read_jsonl(path)]
    memberships = split_memberships(rows, load_dataset_ids(args.data))

    by_exp_method: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        exp = experiment_name(row)
        method = str(row["model_name"])
        if valid_experiments is not None and exp not in valid_experiments:
            continue
        if train_methods is not None and method not in train_methods.get(exp, set()):
            continue
        if not belongs_to_slice(row, memberships):
            continue
        by_exp_method[(exp, method)].append(row)

    if train_methods is not None:
        for exp, methods in train_methods.items():
            for method in methods:
                by_exp_method.setdefault((exp, method), [])

    scores: dict = {
        "_metadata": {
            "slice": SLICE,
            "split_seed": SPLIT_SEED,
            "split_rule": "Per dataset and target-token budget, sort example IDs by SHA-256(seed:dataset:id) and use the second half.",
            "method_source": str(args.train_scores) if train_methods is not None else "outputs",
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
