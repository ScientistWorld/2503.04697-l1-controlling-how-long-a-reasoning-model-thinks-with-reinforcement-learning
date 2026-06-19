#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 21 GB
# Estimated disk usage after extraction: 21 GB
#
# This script writes all fetched artifacts to workspace-local paths so a
# fresh clone can be prepared without relying on machine-specific caches.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads/aime2025

if [ ! -s data/downloads/aime2025/aime2025-I.jsonl ]; then
  curl -L -f https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/aime2025-I.jsonl \
    -o data/downloads/aime2025/aime2025-I.jsonl
fi
if [ ! -s data/downloads/aime2025/aime2025-II.jsonl ]; then
  curl -L -f https://huggingface.co/datasets/opencompass/AIME2025/resolve/main/aime2025-II.jsonl \
    -o data/downloads/aime2025/aime2025-II.jsonl
fi
python3 data/prepare_aime2025.py \
  --data-dir data/downloads/aime2025 \
  --output data/aime2025_eval.jsonl

if [ ! -s data/downloads/L1-Qwen-1.5B-Max/model.safetensors.index.json ]; then
  uv tool run --from huggingface-hub hf download l3lab/L1-Qwen-1.5B-Max \
    --local-dir data/downloads/L1-Qwen-1.5B-Max
fi

if [ ! -s data/downloads/L1-Qwen-1.5B-Exact/model.safetensors.index.json ]; then
  uv tool run --from huggingface-hub hf download l3lab/L1-Qwen-1.5B-Exact \
    --local-dir data/downloads/L1-Qwen-1.5B-Exact
fi

if [ ! -s data/downloads/DeepScaleR-1.5B-Preview/model.safetensors.index.json ]; then
  uv tool run --from huggingface-hub hf download agentica-org/DeepScaleR-1.5B-Preview \
    --local-dir data/downloads/DeepScaleR-1.5B-Preview
fi
