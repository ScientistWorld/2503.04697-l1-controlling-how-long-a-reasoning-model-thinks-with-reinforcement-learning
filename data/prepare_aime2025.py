#!/usr/bin/env python3
"""Prepare the local AIME2025 JSONL copy for length-control evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def iter_rows(data_dir: Path):
    for path in sorted(data_dir.glob("aime2025-*.jsonl")):
        split = path.stem.replace("aime2025-", "")
        with path.open() as f:
            for idx, line in enumerate(f):
                row = json.loads(line)
                yield {
                    "id": f"{split}-{idx:02d}",
                    "dataset": "aime2025",
                    "question": row["question"].strip(),
                    "answer": str(row["answer"]).strip(),
                    "split": split,
                }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/downloads/aime2025"))
    parser.add_argument("--output", type=Path, default=Path("data/aime2025_eval.jsonl"))
    args = parser.parse_args()

    rows = list(iter_rows(args.data_dir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(f"Wrote {len(rows)} examples to {args.output}")


if __name__ == "__main__":
    main()
