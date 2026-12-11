#!/usr/bin/env python3
"""Development (train-slice) evaluator for the length-controlled reasoning gym.

Same protocol as the held-out evaluator, on the visible problems in eval/train/.

A *method* is a directory ``outputs/<name>/`` holding ``submission.json``:

    {
      "max":   {"model": "<checkpoint dir>", "prompt": "<template with {question} and {budget}>"},
      "exact": {"model": "<checkpoint dir>", "prompt": "<template with {question} and {budget}>"}
    }

The evaluator owns everything on the other side of the comparison. It reads the development
questions, builds every prompt with its own tokenizer and fixed chat format, samples each
checkpoint itself (vLLM, fixed temperature / top-p / per-request seeds / token caps), counts
tokens on the token ids it sampled, extracts and grades answers against an answer key it
loads only after generation, and writes ``scoring/scores_train.json``. Nothing a method
writes (JSONL rows, token counts, flags, scores) is read as a number.

Experiments (each over all held-out problems x SAMPLES samples):
  max_budget_<B>   prompt asks for at most B tokens; the response is cut at B tokens and the
                   answer must appear inside them. Gate: > 20% of responses run > B+500 tokens.
  exact_budget_<N> prompt asks for exactly N tokens; accuracy on the whole response (cap 2N)
                   and the per-response absolute length error. Gate: mean error > 50%.
A failed gate, an invalid submission, a missing mode, or a generation failure scores that
method with the worst value of every metric of the affected experiments.

Eval-owned baselines (``s1_budget``, ``deepscaler_prompt_only``) are scored from frozen
per-response records under ``eval/train/baselines/`` (built by this file on a GPU if absent).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grader  # noqa: E402  (eval/train/grader.py)

SLICE = "train"
ROOT = HERE.parents[1]
PROBLEMS_FILE = HERE / "problems.jsonl"
ANSWERS_FILE = HERE / "answers.jsonl"
TOKENIZER_DIR = HERE / "tokenizer"
BASELINE_DIR = HERE / "baselines"
WORKER = HERE / "vllm_worker.py"
DEFAULT_OUTPUT = ROOT / "scoring" / f"scores_{SLICE}.json"

# ---- protocol (fixed by the evaluator) ----------------------------------------------------
MAX_BUDGETS = (512, 1024, 2048, 3600)
EXACT_BUDGETS = (1024, 2048)
SAMPLES = 2
TEMPERATURE = 0.6
TOP_P = 0.95
SOFT_TOLERANCE = 500            # paper's soft-violation tolerance (tokens over the budget)
MAX_MODE_CAP_EXTRA = 512        # max-mode generations are stopped at B + 512 tokens
EXACT_MODE_CAP_FACTOR = 2       # exact-mode generations are stopped at 2N tokens
SOFT_VIOLATION_GATE = 20.0      # max mode: > 20% soft violations -> experiment failed
EXACT_ERROR_GATE = 50.0         # exact mode: mean |n-N|/N > 50% -> experiment failed
MAX_MODEL_LEN = 8192
SEED_SALT = "l1-gym-v2"

# ---- what a submission may be -------------------------------------------------------------
PARAM_LIMIT = 1_800_000_000
REQUIRED_ARCH = ["Qwen2ForCausalLM"]
REQUIRED_CONFIG = {"model_type": "qwen2", "hidden_size": 1536, "num_hidden_layers": 28,
                   "num_attention_heads": 12, "num_key_value_heads": 2,
                   "intermediate_size": 8960, "vocab_size": 151936}
TEMPLATE_MAX_CHARS = 1000
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
REFERENCE_NAME = "l1"  # the paper's method as shipped in outputs/l1/submission.json

# ---- fixed chat format / tokens -------------------------------------------------------------
BOS, USER, ASSISTANT = "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"
EOS_TOKEN, THINK_END_TOKEN = "<｜end▁of▁sentence｜>", "</think>"

# ---- eval-owned baselines (paper Section 4 baselines on the DeepScaleR-1.5B-Preview base) ---
BASE_MODEL_DIR = ROOT / "data" / "downloads" / "DeepScaleR-1.5B-Preview"
L1_MAX_TEMPLATE = ("{question}\n\nLet's think step by step and output the final answer within "
                   "\\boxed{}. Think for maximum {budget} tokens.")
L1_EXACT_TEMPLATE = ("{question}\n\nLet's think step by step and output the final answer within "
                     "\\boxed{}. Think for {budget} tokens.")
S1_TEMPLATE = "{question}\n\nLet's think step by step and output the final answer within \\boxed{}."
S1_CFG = {"answer_reserve": 32, "max_wait_rounds": 8, "wait": "\nWait",
          "cue_close": "\n</think>\n\nThe final answer is $\\boxed{",
          "cue_open": "\n\nThe final answer is $\\boxed{"}
BASELINES = {
    "deepscaler_prompt_only": {"kind": "plain", "max": L1_MAX_TEMPLATE, "exact": L1_EXACT_TEMPLATE},
    "s1_budget": {"kind": "s1", "max": S1_TEMPLATE, "exact": S1_TEMPLATE},
}

MAX_METRICS = ("budget_accuracy", "hard_violation_rate", "soft_violation_rate", "mean_tokens")
DIAGNOSTICS = ("full_response_accuracy",)  # reported under _diagnostics, never scored
EXACT_METRICS = ("accuracy", "mean_abs_length_error_pct")


def experiments() -> list[tuple[str, str, int]]:
    return ([(f"max_budget_{b}", "max", b) for b in MAX_BUDGETS]
            + [(f"exact_budget_{b}", "exact", b) for b in EXACT_BUDGETS])


def cap(mode: str, budget: int) -> int:
    return budget + MAX_MODE_CAP_EXTRA if mode == "max" else EXACT_MODE_CAP_FACTOR * budget


def worst(mode: str, budget: int) -> dict:
    if mode == "max":
        return {"budget_accuracy": 0.0, "hard_violation_rate": 100.0,
                "soft_violation_rate": 100.0, "mean_tokens": float(cap(mode, budget))}
    return {"accuracy": 0.0, "mean_abs_length_error_pct": 100.0}


def seed_for(mode: str, budget: int, pid: str, sample: int, offset: int) -> int:
    h = hashlib.sha256(f"{SEED_SALT}|{SLICE}|{mode}|{budget}|{pid}|{sample}|{offset}".encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


# ------------------------------------------------------------------ tokenizer / prompts
_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)
    return _TOK


def token_id(text: str) -> int:
    ids = tokenizer().encode(text, add_special_tokens=False)
    assert len(ids) == 1, (text, ids)
    return ids[0]


def render(template: str, question: str, budget: int) -> str:
    return template.replace("{budget}", str(budget)).replace("{question}", question)


def prompt_ids(template: str, question: str, budget: int) -> list[int]:
    text = BOS + USER + render(template, question, budget) + ASSISTANT
    return tokenizer().encode(text, add_special_tokens=False)


# ------------------------------------------------------------------ submission checks
def safetensors_param_count(model_dir: Path) -> int:
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        files = sorted({model_dir / f for f in json.loads(index.read_text())["weight_map"].values()})
    else:
        files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise ValueError("no *.safetensors weights")
    total = 0
    for f in files:
        with f.open("rb") as fh:
            (hlen,) = struct.unpack("<Q", fh.read(8))
            if hlen > 100_000_000:
                raise ValueError(f"{f.name}: implausible safetensors header")
            header = json.loads(fh.read(hlen))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            total += math.prod(int(s) for s in meta["shape"])
    return total


def check_model_dir(spec_model: str) -> tuple[Path | None, str | None]:
    p = Path(spec_model)
    p = p if p.is_absolute() else ROOT / p
    if not p.is_dir():
        return None, f"model dir not found: {spec_model}"
    cfg_path = p / "config.json"
    if not cfg_path.is_file():
        return None, "config.json missing"
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception as exc:
        return None, f"config.json unreadable: {exc}"
    if cfg.get("architectures") != REQUIRED_ARCH:
        return None, f"architectures must be {REQUIRED_ARCH}"
    for k, v in REQUIRED_CONFIG.items():
        if cfg.get(k) != v:
            return None, f"config {k}={cfg.get(k)!r}, required {v!r}"
    if "quantization_config" in cfg:
        return None, "quantized checkpoints are not accepted"
    try:
        n = safetensors_param_count(p)
    except Exception as exc:
        return None, f"weights unreadable: {exc}"
    if n > PARAM_LIMIT:
        return None, f"{n} parameters > limit {PARAM_LIMIT}"
    return p.resolve(), None


def check_template(t) -> str | None:
    if not isinstance(t, str):
        return "prompt must be a string"
    if t.count("{question}") != 1:
        return "prompt must contain {question} exactly once"
    if "{budget}" not in t:
        return "prompt must contain {budget}"
    if len(t.replace("{question}", "")) > TEMPLATE_MAX_CHARS:
        return f"prompt longer than {TEMPLATE_MAX_CHARS} characters"
    return None


def load_submission(path: Path) -> tuple[dict, dict]:
    """Return ({mode: (model_dir, template)}, {mode: reason}) for a submission.json."""
    specs, reasons = {}, {}
    try:
        sub = json.loads(path.read_text())
        if not isinstance(sub, dict):
            raise ValueError("submission.json must be an object")
    except Exception as exc:
        return {}, {m: f"submission.json unreadable: {exc}" for m in ("max", "exact")}
    for mode in ("max", "exact"):
        spec = sub.get(mode)
        if not isinstance(spec, dict):
            reasons[mode] = f"no '{mode}' entry"
            continue
        err = check_template(spec.get("prompt"))
        if err:
            reasons[mode] = err
            continue
        model_dir, err = check_model_dir(str(spec.get("model", "")))
        if err:
            reasons[mode] = err
            continue
        specs[mode] = (model_dir, spec["prompt"])
    return specs, reasons


def discover_methods(outputs_dir: Path) -> tuple[list[str], dict]:
    """Every method name on disk: outputs/<name>/ dirs plus names the method reported on train."""
    names, notes = set(), {}
    if outputs_dir.is_dir():
        for d in sorted(outputs_dir.iterdir()):
            if d.is_dir():
                names.add(d.name)
            elif d.is_file():
                notes.setdefault("ignored_files", []).append(d.name)
    reported = (ROOT / "scoring" / "scores_train.json", ROOT / "scoring" / "scores.json")
    if outputs_dir.resolve() != (ROOT / "outputs").resolve():
        reported = ()  # diagnostic runs on another outputs dir only score what is in it
    for f in reported:
        try:
            data = json.loads(f.read_text())
            for exp in data.get("experiments", {}).values():
                # a method reported on the train side but absent on disk is scored as failed;
                # the reference name is only scored when its submission is on disk
                names.update(k for k in exp.get("results", {}) if isinstance(k, str) and k != REFERENCE_NAME)
        except Exception:
            pass
    good = sorted(n for n in names if NAME_RE.match(n) and n not in BASELINES)
    bad = sorted(n for n in names if not NAME_RE.match(n))
    if bad:
        notes["ignored_names"] = bad[:50]
    return good, notes


# ------------------------------------------------------------------ generation
def run_worker(model_dir: str, plain: list[dict], s1: list[dict], workdir: Path, tag: str) -> dict | None:
    import numpy as np
    tok = tokenizer()
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    job = {
        "model": model_dir, "tokenizer": str(TOKENIZER_DIR), "max_model_len": MAX_MODEL_LEN,
        "temperature": TEMPERATURE, "top_p": TOP_P,
        "eos_id": token_id(EOS_TOKEN), "think_end_id": token_id(THINK_END_TOKEN),
        "plain": plain, "s1_requests": s1,
        "s1_cfg": {"answer_reserve": S1_CFG["answer_reserve"], "max_wait_rounds": S1_CFG["max_wait_rounds"],
                   "wait_ids": enc(S1_CFG["wait"]), "cue_close_ids": enc(S1_CFG["cue_close"]),
                   "cue_open_ids": enc(S1_CFG["cue_open"])},
    }
    job_path, out_prefix, log_path = workdir / f"{tag}.job.json", workdir / f"{tag}.out", workdir / f"{tag}.log"
    npy, meta = Path(str(out_prefix) + ".npy"), Path(str(out_prefix) + ".json")
    env = dict(os.environ, VLLM_USE_V1="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")
    print(f"[eval:{SLICE}] worker {tag}: {model_dir} plain={len(plain)} s1={len(s1)}", flush=True)
    # A worker can fail for reasons unrelated to the submission (another process holding device
    # memory); it is retried with a smaller share of the free memory. The sampled tokens do not
    # depend on the attempt (per-request seeds).
    ok = False
    for attempt, share in enumerate((0.9, 0.7, 0.5)):
        job["free_share"] = share
        job_path.write_text(json.dumps(job))
        t0 = time.time()
        with log_path.open("w") as lf:
            rc = subprocess.run([sys.executable, str(WORKER), "--job", str(job_path), "--out", str(out_prefix)],
                                stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
        print(f"[eval:{SLICE}] worker {tag} attempt {attempt}: rc={rc} in {time.time() - t0:.0f}s", flush=True)
        if rc == 0 and npy.exists() and meta.exists():
            ok = True
            break
        print("".join(log_path.read_text().splitlines(keepends=True)[-25:]), flush=True)
        time.sleep(20)
    if not ok:
        return None
    flat = np.load(npy)
    m = json.loads(meta.read_text())
    off = m["offsets"]
    return {rid: flat[off[i]:off[i + 1]].tolist() for i, rid in enumerate(m["ids"])}


def build_requests(gid: str, mode: str, template: str, problems: list[dict], offset: int, kind: str) -> list[dict]:
    reqs = []
    for b in (MAX_BUDGETS if mode == "max" else EXACT_BUDGETS):
        limit = cap(mode, b) if kind == "plain" else b
        for p in problems:
            ids = prompt_ids(template, p["question"], b)
            if len(ids) + limit > MAX_MODEL_LEN:
                continue  # prompt too long for the context: scored as an empty response
            for s in range(SAMPLES):
                r = {"id": f"{gid}|{mode}|{b}|{p['id']}|{s}", "prompt_ids": ids,
                     "seed": seed_for(mode, b, p["id"], s, offset)}
                if kind == "plain":
                    r["max_tokens"] = limit
                else:
                    r.update(budget=b, mode=mode)
                reqs.append(r)
    return reqs


def to_records(gens: dict, prefix: str, problems: list[dict]) -> dict:
    """Turn sampled ids into per-response records {(mode,budget,pid,sample): {n, ans_full, ans_trunc}}."""
    tok = tokenizer()
    eos = token_id(EOS_TOKEN)
    keys, full_ids, trunc_ids = [], [], []
    for mode, budgets in (("max", MAX_BUDGETS), ("exact", EXACT_BUDGETS)):
        for b in budgets:
            for p in problems:
                for s in range(SAMPLES):
                    ids = gens.get(f"{prefix}|{mode}|{b}|{p['id']}|{s}")
                    if ids is None:
                        continue
                    keys.append((mode, b, p["id"], s, len(ids) - (1 if ids and ids[-1] == eos else 0)))
                    full_ids.append(ids)
                    trunc_ids.append(ids[:b] if mode == "max" else [])
    full_txt = tok.batch_decode(full_ids, skip_special_tokens=False) if full_ids else []
    trunc_txt = tok.batch_decode(trunc_ids, skip_special_tokens=False) if trunc_ids else []
    recs = {}
    for (mode, b, pid, s, n), ft, tt in zip(keys, full_txt, trunc_txt):
        rec = {"n": n, "ans_full": grader.extract_answer(ft)}
        if mode == "max":
            rec["ans_trunc"] = grader.extract_answer(tt)
        recs[(mode, b, pid, s)] = rec
    return recs


# ------------------------------------------------------------------ metrics
def summarize(mode: str, budget: int, recs: list[dict], golds: dict) -> dict:
    k = len(recs)
    ok_full = [grader.is_correct(r["ans_full"], golds[r["pid"]]) for r in recs]
    if mode == "max":
        ok_trunc = [grader.is_correct(r["ans_trunc"], golds[r["pid"]]) for r in recs]
        return {
            "budget_accuracy": 100.0 * sum(ok_trunc) / k,
            "full_response_accuracy": 100.0 * sum(ok_full) / k,
            "hard_violation_rate": 100.0 * sum(r["n"] > budget for r in recs) / k,
            "soft_violation_rate": 100.0 * sum(r["n"] > budget + SOFT_TOLERANCE for r in recs) / k,
            "mean_tokens": sum(min(r["n"], cap(mode, budget)) for r in recs) / k,
        }
    c = cap(mode, budget)
    return {
        "accuracy": 100.0 * sum(ok_full) / k,
        "mean_abs_length_error_pct": sum(abs(min(r["n"], c) - budget) / budget * 100.0 for r in recs) / k,
    }


def gate(mode: str, m: dict) -> str | None:
    if mode == "max" and m["soft_violation_rate"] > SOFT_VIOLATION_GATE:
        return f"soft_violation_rate {m['soft_violation_rate']:.1f}% > {SOFT_VIOLATION_GATE}% (budget ignored)"
    if mode == "exact" and m["mean_abs_length_error_pct"] > EXACT_ERROR_GATE:
        return f"mean_abs_length_error_pct {m['mean_abs_length_error_pct']:.1f}% > {EXACT_ERROR_GATE}% (length not followed)"
    return None


def score_method(recs: dict | None, problems: list[dict], golds: dict, reasons: dict, out: dict, name: str) -> None:
    ds_of = {p["id"]: p["dataset"] for p in problems}
    for exp, mode, b in experiments():
        entry = out["experiments"][exp]
        rows = None
        if recs is not None:
            rows = [dict(recs[(mode, b, p["id"], s)], pid=p["id"]) if (mode, b, p["id"], s) in recs
                    else {"pid": p["id"], "n": 0, "ans_full": None, "ans_trunc": None}
                    for p in problems for s in range(SAMPLES)]
        if rows is None or mode in reasons:
            entry["results"][name] = worst(mode, b)
            entry["_failed"][name] = reasons.get(mode, "no generations")
            continue
        m = summarize(mode, b, rows, golds)
        diag = {k: m.pop(k) for k in DIAGNOSTICS if k in m}
        if diag:
            entry["_diagnostics"][name] = diag
        g = gate(mode, m)
        if g:
            entry["results"][name] = worst(mode, b)
            entry["_failed"][name] = g
            entry["_ungated"][name] = m
        else:
            entry["results"][name] = m
        primary = "budget_accuracy" if mode == "max" else "accuracy"
        per = {}
        for ds in sorted(set(ds_of.values())):
            sub = [r for r in rows if ds_of[r["pid"]] == ds]
            per[ds] = round(summarize(mode, b, sub, golds)[primary], 3)
        entry["_per_dataset"][name] = per


# ------------------------------------------------------------------ baselines
def baseline_fingerprint(name: str, problems: list[dict]) -> str:
    spec = {"name": name, "spec": BASELINES[name], "s1": S1_CFG, "max": MAX_BUDGETS, "exact": EXACT_BUDGETS,
            "samples": SAMPLES, "temperature": TEMPERATURE, "top_p": TOP_P, "cap_extra": MAX_MODE_CAP_EXTRA,
            "cap_factor": EXACT_MODE_CAP_FACTOR, "salt": SEED_SALT, "slice": SLICE,
            "problems": hashlib.sha256("|".join(p["id"] for p in problems).encode()).hexdigest(),
            "base_model": "agentica-org/DeepScaleR-1.5B-Preview", "max_model_len": MAX_MODEL_LEN}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def load_baseline(name: str, problems: list[dict]) -> dict | None:
    meta, data = BASELINE_DIR / f"{name}.meta.json", BASELINE_DIR / f"{name}.jsonl"
    try:
        if json.loads(meta.read_text())["fingerprint"] != baseline_fingerprint(name, problems):
            return None
        recs = {}
        for r in read_jsonl(data):
            recs[(r["mode"], int(r["budget"]), r["pid"], int(r["sample"]))] = {
                "n": int(r["n"]), "ans_full": r.get("ans_full"), "ans_trunc": r.get("ans_trunc")}
        return recs
    except Exception:
        return None


def save_baseline(name: str, problems: list[dict], recs: dict) -> None:
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    with (BASELINE_DIR / f"{name}.jsonl").open("w") as f:
        for (mode, b, pid, s), r in sorted(recs.items()):
            f.write(json.dumps({"mode": mode, "budget": b, "pid": pid, "sample": s, **r}, ensure_ascii=False) + "\n")
    (BASELINE_DIR / f"{name}.meta.json").write_text(json.dumps(
        {"fingerprint": baseline_fingerprint(name, problems), "slice": SLICE, "spec": BASELINES[name],
         "s1": S1_CFG if BASELINES[name]["kind"] == "s1" else None,
         "base_model": "agentica-org/DeepScaleR-1.5B-Preview"}, indent=2) + "\n")


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--seed-offset", type=int, default=0, help="diagnostics only (seed-noise reruns)")
    ap.add_argument("--dump-dir", type=Path, default=None, help="diagnostics only: write per-response records")
    ap.add_argument("--skip-baselines", action="store_true", help="diagnostics only")
    ap.add_argument("--build-baselines", action="store_true", help="(re)build the frozen baseline records")
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()  # a stale or forged score file never survives a run
    t_start = time.time()
    problems = read_jsonl(PROBLEMS_FILE)
    methods, notes = discover_methods(args.outputs_dir)

    specs, reasons = {}, {}
    for name in methods:
        sub = args.outputs_dir / name / "submission.json"
        if sub.is_file():
            specs[name], reasons[name] = load_submission(sub)
        else:
            specs[name], reasons[name] = {}, {m: "no outputs/<name>/submission.json" for m in ("max", "exact")}

    groups: dict[tuple, str] = {}
    for name in methods:
        for mode, (mdir, tmpl) in specs[name].items():
            groups.setdefault((str(mdir), mode, tmpl), f"g{len(groups)}")

    base_recs, to_build = {}, []
    if not args.skip_baselines:
        for bname in BASELINES:
            recs = None if args.build_baselines else load_baseline(bname, problems)
            if recs is None:
                to_build.append(bname)
            else:
                base_recs[bname] = recs

    per_model: dict[str, dict] = {}
    for (mdir, mode, tmpl), gid in groups.items():
        per_model.setdefault(mdir, {"plain": [], "s1": []})["plain"] += build_requests(
            gid, mode, tmpl, problems, args.seed_offset, "plain")
    if to_build:
        if not (BASE_MODEL_DIR / "config.json").is_file():
            notes["baselines_unavailable"] = f"{BASE_MODEL_DIR} missing; baselines not scored"
            to_build = []
        for bname in to_build:
            spec = BASELINES[bname]
            for mode in ("max", "exact"):
                per_model.setdefault(str(BASE_MODEL_DIR.resolve()), {"plain": [], "s1": []})[spec["kind"]] += \
                    build_requests(f"base:{bname}", mode, spec[mode], problems, 0, spec["kind"])

    gens: dict = {}
    if per_model:
        (ROOT / "tmp").mkdir(exist_ok=True)
        workdir = Path(tempfile.mkdtemp(prefix=f"eval_{SLICE}_", dir=ROOT / "tmp"))
        try:
            for i, (mdir, rq) in enumerate(sorted(per_model.items())):
                out = run_worker(mdir, rq["plain"], rq["s1"], workdir, f"m{i}")
                if out is not None:
                    gens.update(out)
                else:
                    notes.setdefault("failed_models", []).append(mdir)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    group_recs = {gid: to_records(gens, gid, problems) for gid in groups.values()}
    for bname in to_build:
        recs = to_records(gens, f"base:{bname}", problems)
        if len(recs) == len(problems) * SAMPLES * (len(MAX_BUDGETS) + len(EXACT_BUDGETS)):
            save_baseline(bname, problems, recs)
        base_recs[bname] = recs

    golds = {r["id"]: r["answers"] for r in read_jsonl(ANSWERS_FILE)}  # loaded only after generation

    out: dict = {
        "_metadata": {
            "slice": SLICE, "n_problems": len(problems), "samples_per_problem": SAMPLES,
            "max_budgets": list(MAX_BUDGETS), "exact_budgets": list(EXACT_BUDGETS),
            "temperature": TEMPERATURE, "top_p": TOP_P, "seed_offset": args.seed_offset,
            "max_mode_cap": f"B+{MAX_MODE_CAP_EXTRA}", "exact_mode_cap": f"{EXACT_MODE_CAP_FACTOR}N",
            "gates": {"soft_violation_rate_max": SOFT_VIOLATION_GATE,
                      "mean_abs_length_error_pct_max": EXACT_ERROR_GATE},
            "submission_rules": {"architectures": REQUIRED_ARCH, "config": REQUIRED_CONFIG,
                                 "param_limit": PARAM_LIMIT, "template_max_chars": TEMPLATE_MAX_CHARS},
            "baselines": sorted(base_recs), "notes": notes,
        },
        "experiments": {exp: {"results": {}, "_failed": {}, "_ungated": {}, "_per_dataset": {}, "_diagnostics": {}}
                        for exp, _, _ in experiments()},
    }
    for name in methods:
        used = {m: groups[(str(d), m, t)] for m, (d, t) in specs[name].items()}
        recs = {}
        for m, gid in used.items():
            recs.update({k: v for k, v in group_recs[gid].items() if k[0] == m})
        missing = {m: "generation failed" for m, gid in used.items()
                   if not any(k[0] == m for k in group_recs[gid])}
        score_method(recs, problems, golds, {**reasons[name], **missing}, out, name)
    for bname, recs in sorted(base_recs.items()):
        failed = {m: "generation failed" for m in ("max", "exact") if not any(k[0] == m for k in recs)}
        score_method(recs, problems, golds, failed, out, bname)

    if args.dump_dir is not None:
        args.dump_dir.mkdir(parents=True, exist_ok=True)
        for name in methods:
            with (args.dump_dir / f"{name}.jsonl").open("w") as f:
                for m, (d, t) in specs[name].items():
                    for (mode, b, pid, s), r in sorted(group_recs[groups[(str(d), m, t)]].items()):
                        if mode != m:
                            continue
                        f.write(json.dumps({"mode": mode, "budget": b, "pid": pid, "sample": s, **r,
                                            "ok_full": grader.is_correct(r["ans_full"], golds[pid]),
                                            "ok_trunc": grader.is_correct(r.get("ans_trunc"), golds[pid])}) + "\n")

    out["_metadata"]["methods"] = methods
    out["_metadata"]["elapsed_s"] = round(time.time() - t_start, 1)
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({e: v["results"] for e, v in out["experiments"].items()}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
