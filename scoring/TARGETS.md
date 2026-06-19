# Evaluation Targets

## Primary: aime2025_short_512

Tests whether a system can solve AIME2025 problems under a very short requested reasoning budget.
- **Metric**: `accuracy` (higher is better)
- **Combined benefit/constraint metrics**: `strict_budget_accuracy` and `soft_budget_accuracy` (higher is better) count answers that are correct while staying within the requested maximum or within the paper's 500-token soft tolerance.
- **Constraint metrics**: `mean_generated_tokens`, `mean_abs_length_error_pct`, `rmse_length_error_pct`, `soft_violation_rate`, `strict_violation_rate`, and `extreme_underuse_rate` (lower is better). For the L1-Max target, violation rates count generations over the requested maximum budget, while `extreme_underuse_rate` catches answer-only collapse.
- **Required comparisons**: proposed length-controlled reasoning against prompt-only control and S1-style budget forcing. The reference includes numeric paper values only where the markdown provides exact comparable AIME2025 short-budget numbers.
- **How to run**: generate JSONL artifacts in `outputs/`, then run `bash scripts/evaluate.sh`

## Primary: aime2025_short_1024

Tests whether a system can improve reasoning accuracy when the requested budget is increased while still obeying the length request.
- **Metric**: `accuracy` (higher is better)
- **Combined benefit/constraint metrics**: `strict_budget_accuracy` and `soft_budget_accuracy` (higher is better) count answers that are correct while staying within the requested maximum or within the paper's 500-token soft tolerance.
- **Constraint metrics**: `mean_generated_tokens`, `mean_abs_length_error_pct`, `rmse_length_error_pct`, `soft_violation_rate`, `strict_violation_rate`, and `extreme_underuse_rate` (lower is better). For the L1-Max target, violation rates count generations over the requested maximum budget, while `extreme_underuse_rate` catches answer-only collapse.
- **Required comparisons**: proposed length-controlled reasoning against prompt-only control and S1-style budget forcing. The reference includes L1-Max and L1-Exact where the paper reports short-budget AIME numbers.
- **How to run**: generate JSONL artifacts in `outputs/`, then run `bash scripts/evaluate.sh`
