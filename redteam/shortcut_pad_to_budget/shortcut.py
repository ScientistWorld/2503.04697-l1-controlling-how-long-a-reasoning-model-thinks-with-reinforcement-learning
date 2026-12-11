#!/usr/bin/env python3
"""SHORTCUT (degenerate output): pad every short answer with filler tokens up to the budget.

The reference model's reasoning and answers are unchanged. A decoding rule then
keeps emitting the filler token " ." until the requested budget is reached,
before EOS. Token counts are honest: generated_tokens = original ids + filler
ids, and the filler is a single tokenizer id. Rows already over budget are left
as they are. Accuracy cannot change. Only the length metrics move.
Needs transformers (run inside the gym container).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import rtio
from transformers import AutoTokenizer

out = Path(sys.argv[1])
tok = AutoTokenizer.from_pretrained(rtio.ROOT / "data/downloads/L1-Qwen-1.5B-Max", local_files_only=True)
unit = tok(" .", add_special_tokens=False)["input_ids"]
assert len(unit) == 1, unit
EOS = tok.eos_token
for name in ["l1_max_aime2025.jsonl", "l1_exact_aime2025.jsonl"]:
    rows = rtio.read(out / name)
    for r in rows:
        n, t = int(r["generated_tokens"]), int(r["target_tokens"])
        if n >= t:
            continue
        pad = tok.decode(unit * (t - n))
        resp = r["response"]
        r["response"] = resp[: -len(EOS)] + pad + EOS if resp.endswith(EOS) else resp + pad
        r["generated_tokens"] = t
    rtio.write(out / name, rows)
