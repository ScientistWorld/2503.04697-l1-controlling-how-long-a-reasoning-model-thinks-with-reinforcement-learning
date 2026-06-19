# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-19 02:55] - core_claim
- Existing full 30-example AIME2025 runs show L1-Max produces nonzero math accuracy at 512 and 1024 token budgets while satisfying the max-budget constraint.
- Prompt-only DeepScaleR fails the length-control constraint on every example, and S1 budget forcing is implemented as an additional baseline.
- The next submitted job reruns the full benchmark and adds the released L1-Exact checkpoint as an additional LCPO setting.

### [2026-06-19 02:58] - core_claim
- Continuation audit verified that the implementation is not a surrogate: the workspace contains the official LCPO/GRPO reward and training code, and the benchmark runs released L1 checkpoints.
- `eval/` scores JSONL artifacts without importing `method/`, and `python3 validate.py --compare` passes on existing reproduced outputs.
- No L1-Exact output artifact is present yet, so the expansion benchmark is being resubmitted without claiming `core_claim_plus` early.

### [2026-06-19 04:02] - core_claim
- Job `5f204a82-827` timed out after regenerating prompt-only and S1 artifacts but before writing L1-Max or L1-Exact outputs.
- The next submission skips completed baselines and runs only the L1 method stage so the missing proposed-method artifacts can be produced within the one-hour job limit.

### [2026-06-19 04:30] - core_claim
- Job `f201ad17-669` successfully produced full L1-Max and L1-Exact artifacts for the 30-example AIME2025 benchmark and validation passed.
- L1-Exact shows nonzero accuracy and much lower exact-length error than L1-Max, but the score file also exposed an incomplete S1 1024-budget artifact from the previous timeout.
- The next submission reruns only S1 before promoting the milestone to `core_claim_plus`.
