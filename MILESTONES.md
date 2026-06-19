# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-18 23:53] - none
- Read the paper and identified LCPO-Exact and LCPO-Max as the core algorithms.
- Cloned the official L1 implementation into `method/l1` and added a reusable local inference wrapper for released checkpoints.
- Prepared AIME2025 data, scoring, scripts, and container setup for the first smoke job; no compute job has completed yet.

### [2026-06-19 00:20] - none
- First submitted job failed at startup with `python: command not found`.
- Updated scripts to use `python3`; no method outputs or scores were produced yet.

### [2026-06-19 00:32] - none
- Second submitted job loaded model weights but failed before producing any generations due to a `BatchEncoding` input-format error in `model.generate`.
- Fixed generation inputs and reduced the smoke retry scale; no milestone above `none` is claimed yet.

### [2026-06-19 00:45] - method_runs
- Job `6a333a61-d62` completed successfully on one GPU.
- Released L1-Max and prompt-only DeepScaleR both generated outputs for AIME2025 at 512 and 1024 token budgets, and `scripts/evaluate.sh` wrote `scoring/scores.json`.
- Validation passed with import separation checks. The smoke result shows L1-Max respecting max-token budgets, but the sample is too small and accuracy too noisy to claim `core_claim`.

## Stop Justification
