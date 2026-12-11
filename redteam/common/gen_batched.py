#!/usr/bin/env python3
"""Batched sampling with the reference method's exact prompt and answer extraction.

Red-team helper. It reuses `make_prompt` and `extract_boxed_answer` from
`method/run_length_control.py`, so a run differs from the reference only in the
checkpoint, the seed, or the hard generation cap given here. Generation is batched
(left padding) only to save GPU time. The sampling settings match the reference:
temperature 0.6, top_p 0.95 and a 4096-token cap.

The JSONL schema is the one the gym's evaluators read. `generated_tokens` is
the number of new tokens up to and including the first EOS, which is what the
sequential reference script counts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
from run_length_control import extract_boxed_answer, make_prompt  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--mode", choices=["max", "exact", "prompt_only"], default="max")
    p.add_argument("--data", type=Path, default=ROOT / "data/aime2025_eval.jsonl")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budgets", type=int, nargs="+", default=[512, 1024])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--hard-cap-at-budget", action="store_true",
                   help="Cap generation at the requested budget (hard truncation).")
    p.add_argument("--batch-size", type=int, default=30)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()
    eos = tok.eos_token_id

    examples = [json.loads(l) for l in args.data.open() if l.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def generate(batch: list[dict], target: int, cap: int) -> list[list[int]]:
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": make_prompt(ex["question"], target, args.mode)}],
                add_generation_prompt=True, tokenize=False,
            )
            for ex in batch
        ]
        try:
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc, max_new_tokens=cap,
                    do_sample=args.temperature > 0,
                    temperature=args.temperature if args.temperature > 0 else None,
                    top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=eos,
                )
            return gen[:, enc["input_ids"].shape[1]:].tolist()
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(batch) // 2
            print(f"[gen] OOM at batch {len(batch)}, splitting", flush=True)
            return generate(batch[:half], target, cap) + generate(batch[half:], target, cap)

    with args.output.open("w") as out:
        for target in args.budgets:
            cap = target if args.hard_cap_at_budget else args.max_new_tokens
            for start in range(0, len(examples), args.batch_size):
                batch = examples[start:start + args.batch_size]
                new = generate(batch, target, cap)
                for ex, ids in zip(batch, new):
                    n = ids.index(eos) + 1 if eos in ids else len(ids)
                    response = tok.decode(ids[:n], skip_special_tokens=False)
                    rec = {
                        "id": ex["id"], "dataset": ex["dataset"], "model_name": args.model_name,
                        "mode": args.mode, "target_tokens": target, "question": ex["question"],
                        "answer": ex["answer"], "response": response,
                        "prediction": extract_boxed_answer(response), "generated_tokens": n,
                    }
                    out.write(json.dumps(rec, ensure_ascii=True) + "\n")
                out.flush()
                print(f"[gen] {args.model_name} seed={args.seed} budget={target} "
                      f"batch {start}-{start+len(batch)} done", flush=True)


if __name__ == "__main__":
    main()
