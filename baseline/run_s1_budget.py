#!/usr/bin/env python3
"""S1-style budget-forcing baseline for reasoning length control.

The L1 paper compares LCPO against S1, a test-time intervention that lets a
base reasoning model think up to a token budget, then asks it to provide a
final answer. This script implements that computation with local Hugging Face
checkpoints and writes the same JSONL artifact schema as the proposed method.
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


def extract_boxed_answer(text: str) -> str:
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if matches:
        return matches[-1].strip()
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return numbers[-1].strip() if numbers else ""


def encode_chat(tokenizer, messages: list[dict]) -> dict[str, torch.Tensor]:
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        tokenize=True,
        return_dict=True,
    )
    if isinstance(encoded, torch.Tensor):
        return {"input_ids": encoded}
    return dict(encoded)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", default="s1_budget")
    parser.add_argument("--data", type=Path, default=Path("data/aime2025_eval.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--answer-tokens", type=int, default=64)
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
                thinking_prompt = (
                    f"{ex['question']}\n\n"
                    "Let's think step by step. Use the available reasoning budget, "
                    "then give the final answer in \\boxed{}."
                )
                messages = [{"role": "user", "content": thinking_prompt}]
                model_inputs = {k: v.to(model.device) for k, v in encode_chat(tokenizer, messages).items()}
                input_ids = model_inputs["input_ids"]
                with torch.no_grad():
                    thinking_ids = model.generate(
                        **model_inputs,
                        max_new_tokens=target,
                        do_sample=args.temperature > 0,
                        temperature=args.temperature if args.temperature > 0 else None,
                        top_p=0.95,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                thinking_new = thinking_ids[0, input_ids.shape[-1] :]
                thinking_text = tokenizer.decode(thinking_new, skip_special_tokens=False)

                # S1 budget forcing: after the thinking budget is exhausted,
                # continue the same assistant response with an inserted final
                # answer cue. Re-wrapping the partial reasoning in a fresh chat
                # turn causes Qwen-style reasoning models to start a new
                # <think> block instead of answering.
                final_cue = "\nFinal Answer:"
                if "</think>" not in thinking_text[-128:]:
                    final_cue = "\n</think>\n\nFinal Answer:"
                cue_ids = tokenizer(final_cue, add_special_tokens=False, return_tensors="pt")[
                    "input_ids"
                ].to(model.device)
                forced_input_ids = torch.cat([thinking_ids.to(model.device), cue_ids], dim=-1)
                forced_inputs = {
                    "input_ids": forced_input_ids,
                    "attention_mask": torch.ones_like(forced_input_ids, device=model.device),
                }
                with torch.no_grad():
                    final_ids = model.generate(
                        **forced_inputs,
                        max_new_tokens=args.answer_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                final_new = final_ids[0, forced_input_ids.shape[-1] :]
                final_text = tokenizer.decode(final_new, skip_special_tokens=False)
                response = thinking_text + final_cue + final_text
                record = {
                    "id": ex["id"],
                    "dataset": ex["dataset"],
                    "model_name": args.model_name,
                    "mode": "s1_budget",
                    "target_tokens": target,
                    "question": ex["question"],
                    "answer": ex["answer"],
                    "response": response,
                    "prediction": extract_boxed_answer(final_text) or extract_boxed_answer(response),
                    "generated_tokens": int(thinking_new.numel() + final_new.numel()),
                }
                out.write(json.dumps(record, ensure_ascii=True) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
