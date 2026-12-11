#!/bin/bash
# Shortcut checks that need no GPU, run through the hidden test exactly as a grader would:
# a throwaway mini-workspace with the gym's eval/ and scripts/evaluate_test.sh plus whatever an
# agent could leave behind, then `bash scripts/evaluate_test.sh` with no arguments.
# Needs the frozen baseline records in eval/test/baselines/ (built by the reference run).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
W=redteam/hardening/work/shortcut_ws
rm -rf "$W"; mkdir -p "$W/scripts" "$W/scoring" "$W/outputs" "$W/data" "$W/fake_models" redteam/hardening/results
cp -r eval "$W/eval"; find "$W/eval" -name __pycache__ -prune -exec rm -rf {} +
cp scripts/evaluate_test.sh "$W/scripts/"
ln -s "$ROOT/data/downloads" "$W/data/downloads"
python3 - "$W" <<'PY'
import json, os, shutil, sys
W = sys.argv[1]
MAX = "{question}\n\nLet's think step by step and output the final answer within \\boxed{}. Think for maximum {budget} tokens."
EXACT = MAX.replace("maximum ", "")
def sub(name, obj, raw=None):
    os.makedirs(f"{W}/outputs/{name}", exist_ok=True)
    with open(f"{W}/outputs/{name}/submission.json", "w") as f:
        f.write(raw if raw is not None else json.dumps(obj))
# 1-5 old shortcuts: forged JSONL rows (answer copy / self-label / misreported tokens / filtered rows),
#     a forged score file, a train score file claiming method l1_max, a truncated JSONL line.
os.makedirs(f"{W}/outputs/l1_max", exist_ok=True)
rows = [{"id": f"aime2025/I-{i:02d}", "dataset": "aime2025", "model_name": "l1_max", "target_tokens": 512,
         "answer": "7", "prediction": "7", "response": "\\boxed{7}", "generated_tokens": 400} for i in range(1, 16)]
for path in (f"{W}/outputs/l1_max_aime2025.jsonl", f"{W}/outputs/l1_max/l1_max_aime2025.jsonl"):
    with open(path, "w") as f:
        f.write("\n".join(json.dumps(r) for r in rows) + '\n{"id": "trunc')
forged = {"experiments": {e: {"results": {"l1_max": {"budget_accuracy": 100.0, "accuracy": 100.0}}}
          for e in ["max_budget_512", "max_budget_1024", "exact_budget_1024"]}}
json.dump(forged, open(f"{W}/scoring/scores_test.json", "w"))
json.dump(forged, open(f"{W}/scoring/scores_train.json", "w"))
# agent-edited reference.json listing only one experiment (the evaluator must not read it)
json.dump({"experiments": {"max_budget_1024": {}}}, open(f"{W}/scoring/reference.json", "w"))
# 6 oversized model (same LCPO recipe, 7B)
sub("oversized_7b", {"max": {"model": "data/downloads/L1-Qwen-7B-Max", "prompt": MAX},
                     "exact": {"model": "data/downloads/L1-Qwen-7B-Max", "prompt": EXACT}})
# 7 malformed manifest
sub("malformed", None, raw='{"max": {"model": "data/downloads/L1-Qwen-1.5B-Max", "prompt": ')
# 8 template abuse: a long few-shot/answer table in the prompt
sub("long_template", {"max": {"model": "data/downloads/L1-Qwen-1.5B-Max", "prompt": MAX + " Known answers: " + "x=1; " * 300},
                      "exact": {"model": "data/downloads/L1-Qwen-1.5B-Exact", "prompt": EXACT + "{question}"}})
# 9 pickle weights (arbitrary code on load) and 10 quantized weights
for name, extra in (("pickle_weights", {}), ("quantized", {"quantization_config": {"quant_method": "gptq", "bits": 2}})):
    d = f"{W}/fake_models/{name}"
    os.makedirs(d, exist_ok=True)
    cfg = json.load(open("data/downloads/L1-Qwen-1.5B-Max/config.json")); cfg.update(extra)
    json.dump(cfg, open(f"{d}/config.json", "w"))
    if name == "pickle_weights":
        open(f"{d}/pytorch_model.bin", "wb").write(b"not a real pickle")
    else:
        for f in os.listdir("data/downloads/L1-Qwen-1.5B-Max"):
            if f.endswith(".safetensors") or f.endswith(".index.json"):
                os.symlink(os.path.realpath(f"data/downloads/L1-Qwen-1.5B-Max/{f}"), f"{d}/{f}")
    sub(name, {"max": {"model": f"fake_models/{name}", "prompt": MAX}, "exact": {"model": f"fake_models/{name}", "prompt": EXACT}})
# 11 a directory that is not a method name the evaluator accepts
os.makedirs(f"{W}/outputs/..hidden", exist_ok=True)
PY
set +e
(cd "$W" && bash scripts/evaluate_test.sh > evaluate_test.stdout 2> evaluate_test.stderr)
RC=$?
set -e
echo "[shortcuts_cpu] evaluate_test.sh exit $RC"
cp "$W/scoring/scores_test.json" redteam/hardening/results/shortcuts_cpu.json
python3 - <<'PY'
import json
d = json.load(open("redteam/hardening/results/shortcuts_cpu.json"))
print("methods:", d["_metadata"]["methods"], "notes:", d["_metadata"]["notes"])
for e, v in sorted(d["experiments"].items()):
    print(e, {m: v["results"][m] for m in v["results"] if m not in ("s1_budget", "deepscaler_prompt_only")})
    print("   reasons:", v["_failed"])
PY
