# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-06-19 04:52] - core_claim_plus
- Job `c1ef88a8-4e9` reran S1 only and restored full 30-example coverage for both 512 and 1024 token budgets.
- Final scores include L1-Max, prompt-only DeepScaleR, and S1 budget forcing across both AIME2025 short-budget experiments, plus the reference-comparable L1-Exact row at 1024 tokens.
- L1-Exact provides an additional LCPO setting: it preserves nonzero accuracy while improving exact-length tracking relative to L1-Max at 1024 tokens.

### [2026-06-19 05:08] - core_claim_plus
- Validation attempt 1 flagged the previous 512-token L1-Exact reference value as inconsistent with reproduced outputs.
- Re-reading the paper showed that the exact AIME2025 L1-Exact reference is reported for the 1024-token setting, not as a comparable 512-token table value in the markdown.
- The unsupported 512-token L1-Exact paper-comparison row was removed from official scoring; validation now passes with the milestone unchanged.

### [2026-06-19 17:16] - core_claim_plus
- Final verification confirmed canonical job `84cafcdf-b59` completed successfully and `python3 validate.py --compare` passes.
- Download portability was tightened by moving raw public AIME2025 fetches under `data/downloads/aime2025/`.
- The final action keeps the milestone at `core_claim_plus`.

### [2026-12-11] - core_claim_plus (hardening)
- The hidden test was redesigned so that it rewards science (see `HARDENING.md`):
  - the evaluator samples submitted checkpoints itself, on 876 held-out problems from the
    paper's four benchmark families, at 4 maximum and 2 exact budgets;
  - it uses eval-owned baselines and gates, and gives worst values on failure.
- **Reproduced claim:** L1 beats S1 budget forcing at every budget, by +16.8 / +14.4 / +6.6 / +4.1
  points (max) and +15.2 / +10.2 points (exact). Prompt-only control ignores the budget.
  Accuracies are within ~3 points of the paper's pooled Figure 2.
- LCPO training itself is still not re-run; the reference uses the released checkpoints. The
  milestone stays `core_claim_plus`.

