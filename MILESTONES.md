# Reproduction Milestones

**Current: core_claim**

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

### [2026-06-19 01:16] - core_claim
- Job `e7f91af2-0b5` completed the full 30-example AIME2025 reproduction at 512 and 1024 token budgets.
- L1-Max achieved nonzero AIME accuracy while keeping a 0.0% over-budget violation rate at both budgets.
- Prompt-only DeepScaleR achieved higher raw accuracy but violated the requested budget on 100.0% of examples, demonstrating the paper's core claim that LCPO-trained L1-Max provides useful reasoning under controlled token budgets.

## Stop Justification
- Stopped at `core_claim` because the central L1-Max length-control claim is reproduced on the full AIME2025 benchmark slice in this gym. Remaining extensions are L1-Exact, other datasets, and additional token budgets.
