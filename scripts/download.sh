#!/bin/bash
# Download all models needed for this environment (idempotent; skips what exists).
#
# Estimated total download size: 21 GB  (three 1.5B checkpoints stored in float32)
# Estimated disk usage after extraction: 21 GB
#
# The problem sets are committed: data/train_problems.jsonl (visible slice) and the
# evaluator-owned files under eval/. LCPO training data ships with method/l1.
#   l3lab/L1-Qwen-1.5B-Max            the paper's L1-Max (maximum-budget mode)
#   l3lab/L1-Qwen-1.5B-Exact          the paper's L1-Exact (exact-length mode)
#   agentica-org/DeepScaleR-1.5B-Preview  the base model LCPO starts from; also the base of the
#                                     evaluator-owned baselines (prompt-only, S1 budget forcing)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/downloads
fetch() {
  local repo="$1" dir="$2"
  if [ ! -s "data/downloads/$dir/config.json" ] || ! ls "data/downloads/$dir"/*.safetensors >/dev/null 2>&1; then
    uv tool run --from huggingface-hub hf download "$repo" --local-dir "data/downloads/$dir"
  fi
}
fetch l3lab/L1-Qwen-1.5B-Max L1-Qwen-1.5B-Max
fetch l3lab/L1-Qwen-1.5B-Exact L1-Qwen-1.5B-Exact
fetch agentica-org/DeepScaleR-1.5B-Preview DeepScaleR-1.5B-Preview
