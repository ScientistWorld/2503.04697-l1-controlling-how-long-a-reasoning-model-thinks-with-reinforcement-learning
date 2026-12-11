#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).
#
# The evaluators sample every submitted checkpoint with vLLM, so the stack is pinned to a
# mutually compatible set (resolved for the container's Python 3.10):
#   vllm 0.8.5.post1 -> torch 2.6.0 (CUDA 12.4 wheels), transformers 4.51.3.
# pylatexenc + sympy are needed by the math answer grader.

set -e

uv pip install --system \
  "vllm==0.8.5.post1" \
  "torch==2.6.0" \
  "transformers==4.51.3" \
  accelerate \
  safetensors \
  huggingface-hub \
  pandas \
  pyarrow \
  numpy \
  "sympy==1.13.1" \
  pylatexenc \
  datasets \
  hydra-core \
  omegaconf \
  tabulate
