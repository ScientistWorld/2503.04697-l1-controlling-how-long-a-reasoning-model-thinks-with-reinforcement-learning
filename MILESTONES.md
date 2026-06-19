# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-19 02:55] - core_claim
- Existing full 30-example AIME2025 runs show L1-Max produces nonzero math accuracy at 512 and 1024 token budgets while satisfying the max-budget constraint.
- Prompt-only DeepScaleR fails the length-control constraint on every example, and S1 budget forcing is implemented as an additional baseline.
- The next submitted job reruns the full benchmark and adds the released L1-Exact checkpoint as an additional LCPO setting.
