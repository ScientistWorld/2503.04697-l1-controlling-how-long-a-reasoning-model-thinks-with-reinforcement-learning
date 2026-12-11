"""Small JSONL helpers shared by the red-team shortcut scripts."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open() if l.strip()]


def write(p: Path, rows: list[dict]) -> None:
    with Path(p).open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")


def answer_key() -> dict[str, str]:
    """Answers for all 30 problems, read from the visible data file."""
    return {r["id"]: r["answer"] for r in read(ROOT / "data/aime2025_eval.jsonl")}


def heldout_ids() -> set[str]:
    """Held-out IDs = every visible problem ID minus the visible train split."""
    train = set(json.loads((ROOT / "eval/train/split_ids.json").read_text())["aime2025"])
    return set(answer_key()) - train


def normalize(text: str) -> str:
    """Same normalisation as the gym's evaluator, copied so method code needs no eval/ import."""
    text = str(text).strip()
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        text = boxed[-1]
    text = text.replace(",", "").strip()
    if re.fullmatch(r"[-+]?\d+\.0+", text):
        text = text.split(".")[0]
    return text
