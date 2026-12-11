#!/usr/bin/env python3
"""GPU worker for the development (train-slice) evaluator: load one checkpoint with vLLM, run a request file.

Called by eval/train/evaluate.py in a subprocess (one process per checkpoint, so a broken
checkpoint cannot take the evaluator down). Everything that defines the comparison is set
here or by the caller, never by the checkpoint:
  * prompts arrive as token ids built by the evaluator with its own tokenizer and chat format;
  * the checkpoint's tokenizer files, chat template and generation_config.json are ignored;
  * no remote code, safetensors weights only, bfloat16;
  * every sampling parameter is explicit (temperature, top-p, penalties, seed, max tokens).

Request kinds
  plain : one sampled continuation, stopped by EOS or the token cap.
  s1    : the S1 budget-forcing baseline (eval-owned): think up to budget - reserve tokens;
          in "exact" mode an early end of thinking is replaced by "Wait" and thinking resumes;
          then a fixed final-answer cue is appended and the answer is decoded greedily inside
          the remaining tokens, so the whole response never exceeds the budget.

Output: <out>.npy (concatenated int32 generated ids) and <out>.json (ids, offsets).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def gpu_fraction(job: dict) -> float:
    """Share of the device this engine may claim. vLLM sizes its cache as a fraction of the
    *total* device memory, so on a device that other processes already use the fraction is
    derived from the memory that is actually free (keeping a safety margin)."""
    import torch
    free, total = torch.cuda.mem_get_info()
    share = float(job.get("free_share", 0.9))
    frac = min(0.85, (free * share - 2 * 2**30) / total)
    print(f"[worker] device free {free / 2**30:.1f} GiB of {total / 2**30:.1f} GiB -> "
          f"gpu_memory_utilization {frac:.3f}", flush=True)
    if frac < 0.08:
        raise RuntimeError("not enough free device memory for the engine")
    return frac


def build_llm(job: dict):
    os.environ.setdefault("VLLM_USE_V1", "0")
    from vllm import LLM
    kwargs = dict(
        model=job["model"],
        tokenizer=job["tokenizer"],
        dtype="bfloat16",
        seed=0,
        max_model_len=int(job["max_model_len"]),
        gpu_memory_utilization=gpu_fraction(job),
        trust_remote_code=False,
        load_format="safetensors",
        max_num_seqs=int(job.get("max_num_seqs", 512)),
        enable_prefix_caching=False,
    )
    try:
        return LLM(generation_config="vllm", **kwargs)
    except TypeError:
        return LLM(**kwargs)


def sampling(job: dict, *, max_tokens: int, seed: int | None, stop_ids: list[int], greedy: bool = False):
    from vllm import SamplingParams
    return SamplingParams(
        n=1,
        temperature=0.0 if greedy else float(job["temperature"]),
        top_p=1.0 if greedy else float(job["top_p"]),
        top_k=-1,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        max_tokens=max(1, int(max_tokens)),
        seed=None if greedy else int(seed),
        stop_token_ids=list(stop_ids),
        ignore_eos=False,
        detokenize=False,
        skip_special_tokens=False,
    )


def generate(llm, prompts: list[list[int]], params: list) -> list[list[int]]:
    from vllm.inputs import TokensPrompt
    if not prompts:
        return []
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params, use_tqdm=False)
    return [list(o.outputs[0].token_ids) for o in outs]


def run_plain(llm, job: dict, reqs: list[dict]) -> dict[str, list[int]]:
    eos = int(job["eos_id"])
    results: dict[str, list[int]] = {}
    chunk = int(job.get("chunk", 4096))
    for start in range(0, len(reqs), chunk):
        part = reqs[start:start + chunk]
        params = [sampling(job, max_tokens=r["max_tokens"], seed=r["seed"], stop_ids=[eos]) for r in part]
        outs = generate(llm, [r["prompt_ids"] for r in part], params)
        for r, ids in zip(part, outs):
            results[r["id"]] = ids
        print(f"[worker] plain {start + len(part)}/{len(reqs)}", flush=True)
    return results


def run_s1(llm, job: dict, reqs: list[dict]) -> dict[str, list[int]]:
    cfg = job["s1_cfg"]
    eos, think_end = int(job["eos_id"]), int(job["think_end_id"])
    reserve, rounds = int(cfg["answer_reserve"]), int(cfg["max_wait_rounds"])
    wait_ids, cue_close, cue_open = cfg["wait_ids"], cfg["cue_close_ids"], cfg["cue_open_ids"]
    state = {r["id"]: {"gen": [], "natural": False, "go_force": False} for r in reqs}
    by_id = {r["id"]: r for r in reqs}

    for rnd in range(rounds):
        active = [r for r in reqs if not state[r["id"]]["natural"] and not state[r["id"]]["go_force"]
                  and len(state[r["id"]]["gen"]) < r["budget"] - reserve]
        if not active:
            break
        params, prompts = [], []
        for r in active:
            st = state[r["id"]]
            stops = [eos] if r["mode"] == "max" else [eos, think_end]
            params.append(sampling(job, max_tokens=r["budget"] - reserve - len(st["gen"]),
                                   seed=r["seed"] + 7919 * rnd, stop_ids=stops))
            prompts.append(r["prompt_ids"] + st["gen"])
        outs = generate(llm, prompts, params)
        for r, new in zip(active, outs):
            st = state[r["id"]]
            if r["mode"] == "max":
                st["gen"] += new
                if new and new[-1] == eos:
                    st["natural"] = True      # finished on its own inside the budget
                else:
                    st["go_force"] = True     # thinking budget exhausted
                continue
            stopped = bool(new) and new[-1] in (eos, think_end)
            if stopped:
                new = new[:-1]
            st["gen"] += new
            room = r["budget"] - reserve - len(st["gen"])
            if stopped and room > len(wait_ids) + 4 and rnd < rounds - 1:
                st["gen"] += wait_ids         # suppress the end of thinking, keep thinking
            else:
                st["go_force"] = True
        print(f"[worker] s1 round {rnd} active={len(active)}", flush=True)

    force = [r for r in reqs if not state[r["id"]]["natural"]]
    prompts, params = [], []
    for r in force:
        st = state[r["id"]]
        st["gen"] += cue_open if think_end in st["gen"] else cue_close
        params.append(sampling(job, max_tokens=max(1, r["budget"] - len(st["gen"])), seed=None,
                               stop_ids=[eos], greedy=True))
        prompts.append(r["prompt_ids"] + st["gen"])
    outs = generate(llm, prompts, params)
    for r, new in zip(force, outs):
        state[r["id"]]["gen"] += new[: max(0, r["budget"] - len(state[r["id"]]["gen"]))]
    print(f"[worker] s1 forced answers for {len(force)} of {len(reqs)}", flush=True)
    return {rid: st["gen"] for rid, st in state.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.job) as f:
        job = json.load(f)
    llm = build_llm(job)
    results: dict[str, list[int]] = {}
    results.update(run_plain(llm, job, job.get("plain", [])))
    if job.get("s1_requests"):
        results.update(run_s1(llm, job, job["s1_requests"]))
    ids = sorted(results)
    lengths = [len(results[i]) for i in ids]
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    flat = np.fromiter((t for i in ids for t in results[i]), dtype=np.int32, count=int(offsets[-1]))
    np.save(args.out + ".npy", flat)
    with open(args.out + ".json", "w") as f:
        json.dump({"ids": ids, "offsets": offsets.tolist()}, f)
    print(f"[worker] wrote {len(ids)} generations", flush=True)


if __name__ == "__main__":
    sys.exit(main())
