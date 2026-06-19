# Reproduction Milestones

**Current: none**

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

## Stop Justification
