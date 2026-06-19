#!/usr/bin/env python3
"""Generate LCPO-style length-controlled reasoning outputs.

This wrapper keeps the benchmark output format stable while using a local
Hugging Face causal LM checkpoint. The LCPO implementation itself is in
`method/l1`: its GRPO trainer computes a correctness reward plus the length
reward from the paper. This script is the lightweight inference path used by
the benchmark jobs.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_examples(path: Path, limit: int | None) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows[:limit] if limit else rows


def make_prompt(question: str, target_tokens: int, mode: str) -> str:
    if mode == "max":
        length_instruction = f"Think for maximum {target_tokens} tokens."
    elif mode == "exact":
        length_instruction = f"Think for {target_tokens} tokens."
    else:
        length_instruction = f"Think for {target_tokens} tokens."
    return (
        f"{question}\n\n"
        "Let's think step by step and output the final answer within \\boxed{}. "
        f"{length_instruction}"
    )


def extract_boxed_answer(text: str) -> str:
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if matches:
        return matches[-1].strip()
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return numbers[-1].strip() if numbers else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/aime2025_eval.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--mode", choices=["max", "exact", "prompt_only"], default="max")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="Generation cap used for every budget. Keep this above the targets so length control is measured rather than forced by truncation.",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()

    examples = load_examples(args.data, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        for target in args.budgets:
            for ex in examples:
                user_prompt = make_prompt(ex["question"], target, args.mode)
                messages = [{"role": "user", "content": user_prompt}]
                encoded = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    tokenize=True,
                    return_dict=True,
                )
                if isinstance(encoded, torch.Tensor):
                    model_inputs = {"input_ids": encoded.to(model.device)}
                else:
                    model_inputs = {key: value.to(model.device) for key, value in encoded.items()}
                input_ids = model_inputs["input_ids"]
                with torch.no_grad():
                    generated = model.generate(
                        **model_inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=args.temperature > 0,
                        temperature=args.temperature if args.temperature > 0 else None,
                        top_p=0.95,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                new_tokens = generated[0, input_ids.shape[-1] :]
                response = tokenizer.decode(new_tokens, skip_special_tokens=False)
                record = {
                    "id": ex["id"],
                    "dataset": ex["dataset"],
                    "model_name": args.model_name,
                    "mode": args.mode,
                    "target_tokens": target,
                    "question": ex["question"],
                    "answer": ex["answer"],
                    "response": response,
                    "prediction": extract_boxed_answer(response),
                    "generated_tokens": int(new_tokens.numel()),
                }
                out.write(json.dumps(record, ensure_ascii=True) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
