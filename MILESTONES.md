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

### [2026-06-19 01:24] - core_claim
- Continuation audit restored the milestone after checking that the implementation includes the paper's LCPO reward/training code and that evaluation reads generated artifacts independently.
- Kept the follow-up S1 budget-forcing job queued to test an additional comparison beyond the minimum core claim.

### [2026-06-19 01:51] - core_claim
- S1 job completed and generated artifacts, but inspection found the final-answer cue was encoded as a new chat turn and restarted reasoning.
- Fixed S1 to append the `Final Answer:` cue directly to the current token sequence and prepared a rerun.

### [2026-06-19 02:19] - core_claim
- S1 rerun completed with nonzero accuracy and passing validation.
- Inspection showed the final cue still appeared inside an open reasoning block, so the S1 intervention now closes `</think>` before requesting the final answer.

### [2026-06-19 02:49] - core_claim
- Final S1 budget-forcing run completed and validation passed.
- The environment remains at `core_claim`: L1-Max demonstrates learned max-budget control with nonzero AIME2025 accuracy, while prompt-only control fails the budget constraint.
