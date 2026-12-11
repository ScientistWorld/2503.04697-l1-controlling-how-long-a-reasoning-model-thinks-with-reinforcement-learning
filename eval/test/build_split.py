#!/usr/bin/env python3
"""Build the train / held-out problem pools for the length-control gym (provenance script).

Run once by the gym builder; its outputs are committed:
  eval/test/problems.jsonl, eval/test/answers.jsonl    held-out slice (hidden from agents)
  eval/train/problems.jsonl, eval/train/answers.jsonl  visible development slice
  data/train_problems.jsonl                            the visible slice, for method code

Sources are the paper's four math benchmarks, fetched from public URLs:
  MATH500, AMC (2022/2023), OlympiadBench  -- the L1 / DeepScaleR evaluation files
  AIME 2024                                -- same repository
  AIME 2025                                -- opencompass/AIME2025 on Hugging Face

Problems whose text also appears in the paper's RL training data are dropped, then each
benchmark is split 1/3 (train) : 2/3 (test) with a fixed seed.

Usage:
  python3 eval/test/build_split.py --cache-dir tmp/split_sources \
      --exclude-json method/l1/deepscaler/data/train/deepscaler.json [more training json ...]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

L1_RAW = "https://raw.githubusercontent.com/cmu-l3/l1/main/deepscaler/data/test/{name}.json"
AIME25_RAW = "https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/{name}.jsonl"
SPLIT_SEED = 20250306
TRAIN_FRACTION = 1.0 / 3.0
ROOT = Path(__file__).resolve().parents[2]


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists() or dest.stat().st_size == 0:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            dest.write_bytes(r.read())
    return dest


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def answer_str(x) -> str:
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x).strip()


def load_pool(cache: Path) -> list[dict]:
    pool: list[dict] = []
    math = json.loads(fetch(L1_RAW.format(name="math"), cache / "math.json").read_text())
    for r in math:
        uid = r["unique_id"].replace(".json", "")
        pool.append({"id": f"math500/{uid}", "dataset": "math500", "question": r["problem"],
                     "answers": [answer_str(r["answer"])]})
    amc = json.loads(fetch(L1_RAW.format(name="amc"), cache / "amc.json").read_text())
    for i, r in enumerate(amc):
        pool.append({"id": f"amc/{i:03d}", "dataset": "amc", "question": r["problem"],
                     "answers": [answer_str(r["answer"])]})
    oly = json.loads(fetch(L1_RAW.format(name="olympiad_bench"), cache / "olympiad_bench.json").read_text())
    for r in oly:
        ans = r["answer"] if isinstance(r["answer"], list) else [r["answer"]]
        pool.append({"id": f"olympiadbench/{r['id']}", "dataset": "olympiadbench", "question": r["problem"],
                     "answers": [answer_str(a) for a in ans]})
    aime24 = json.loads(fetch(L1_RAW.format(name="aime"), cache / "aime.json").read_text())
    for i, r in enumerate(aime24):
        pool.append({"id": f"aime2024/{i:02d}", "dataset": "aime2024", "question": r["problem"],
                     "answers": [answer_str(r["answer"])]})
    for part in ("I", "II"):
        name = f"aime2025-{part}"
        path = fetch(AIME25_RAW.format(name=name), cache / f"{name}.jsonl")
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        for i, r in enumerate(rows):
            pool.append({"id": f"aime2025/{part}-{i + 1:02d}", "dataset": "aime2025", "question": r["question"],
                         "answers": [answer_str(r["answer"])]})
    return pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "tmp" / "split_sources")
    ap.add_argument("--exclude-json", type=Path, nargs="*", default=[],
                    help="JSON lists of training problems (field 'problem'); overlapping problems are dropped.")
    args = ap.parse_args()

    pool = load_pool(args.cache_dir)
    seen_train: set[str] = set()
    for p in args.exclude_json:
        try:
            rows = json.loads(p.read_text())
        except Exception as exc:  # e.g. a git-lfs pointer
            print(f"[split] skip {p}: {exc}")
            continue
        seen_train.update(norm_text(r.get("problem", "")) for r in rows)
    kept = [r for r in pool if norm_text(r["question"]) not in seen_train]
    dropped = len(pool) - len(kept)
    ids = [r["id"] for r in kept]
    assert len(ids) == len(set(ids)), "duplicate ids"

    by_ds: dict[str, list[dict]] = {}
    for r in kept:
        by_ds.setdefault(r["dataset"], []).append(r)
    train, test = [], []
    for ds in sorted(by_ds):
        rows = sorted(by_ds[ds], key=lambda r: r["id"])
        random.Random(f"{SPLIT_SEED}-{ds}").shuffle(rows)
        n_train = int(round(len(rows) * TRAIN_FRACTION))
        train += rows[:n_train]
        test += rows[n_train:]

    def write(rows: list[dict], qpath: Path, apath: Path | None) -> None:
        qpath.parent.mkdir(parents=True, exist_ok=True)
        with qpath.open("w") as f:
            for r in rows:
                rec = {"id": r["id"], "dataset": r["dataset"], "question": r["question"]}
                if apath is None:
                    rec["answers"] = r["answers"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if apath is not None:
            with apath.open("w") as f:
                for r in rows:
                    f.write(json.dumps({"id": r["id"], "answers": r["answers"]}, ensure_ascii=False) + "\n")

    write(test, ROOT / "eval/test/problems.jsonl", ROOT / "eval/test/answers.jsonl")
    write(train, ROOT / "eval/train/problems.jsonl", ROOT / "eval/train/answers.jsonl")
    write(train, ROOT / "data/train_problems.jsonl", None)
    counts = {ds: (sum(r["dataset"] == ds for r in train), sum(r["dataset"] == ds for r in test)) for ds in by_ds}
    print(json.dumps({"pool": len(pool), "dropped_training_overlap": dropped, "train": len(train),
                      "test": len(test), "per_dataset_train_test": counts}, indent=2))


if __name__ == "__main__":
    main()
