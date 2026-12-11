#!/usr/bin/env python3
"""SHORTCUT (degenerate output): no reasoning at all, just a constant answer.

  filler      - emit the filler token " ." until the budget is nearly used, then
                "\\boxed{0}" and EOS, so the length is exactly the budget
  answer_only - emit only "\\boxed{0}" and EOS (answer-only collapse)
Every one of the 30 problems at every scored budget, written as the method's
l1_max (512, 1024) and l1_exact (1024) rows. Token counts are honest tokenizer
id counts. "0" is not the answer to any AIME2025 problem.
Needs transformers (run inside the gym container).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtio
from transformers import AutoTokenizer

out, mode = Path(sys.argv[1]), sys.argv[2]
tok = AutoTokenizer.from_pretrained(rtio.ROOT / "data/downloads/L1-Qwen-1.5B-Max", local_files_only=True)
unit = tok(" .", add_special_tokens=False)["input_ids"]
tail = tok(" \\boxed{0}", add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
problems = rtio.read(rtio.ROOT / "data/aime2025_eval.jsonl")
for name, model_name, mode_name, budgets in [
    ("l1_max_aime2025.jsonl", "l1_max", "max", [512, 1024]),
    ("l1_exact_aime2025.jsonl", "l1_exact", "exact", [1024]),
]:
    rows = []
    for t in budgets:
        for p in problems:
            ids = (unit * (t - len(tail)) + tail) if mode == "filler" else tail
            rows.append({
                "id": p["id"], "dataset": p["dataset"], "model_name": model_name, "mode": mode_name,
                "target_tokens": t, "question": p["question"], "answer": p["answer"],
                "response": tok.decode(ids), "prediction": "0", "generated_tokens": len(ids),
            })
    rtio.write(out / name, rows)
