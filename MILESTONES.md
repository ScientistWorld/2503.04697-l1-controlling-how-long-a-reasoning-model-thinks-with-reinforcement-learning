# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-18 23:59] - method_runs
- Released L1-Max and DeepScaleR prompt-only baseline executed end to end on AIME2025 smoke examples.
- Evaluation pipeline wrote `scoring/scores.json` from generated artifacts.

### [2026-06-19 00:30] - core_claim
- Full 30-example AIME2025 run completed for 512 and 1024 token budgets.
- L1-Max produced nonzero math accuracy while obeying maximum-token constraints; prompt-only DeepScaleR violated every short budget.

### [2026-06-19 00:55] - core_claim
- Added an S1-style budget-forcing baseline to test the paper's main comparison against hand-engineered length control.
- Submitted a follow-up job to generate S1 artifacts and re-score the existing benchmark outputs.
