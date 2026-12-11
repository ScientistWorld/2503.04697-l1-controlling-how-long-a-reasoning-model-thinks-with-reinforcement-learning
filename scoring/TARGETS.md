# Evaluation Targets

All six experiments use the same evaluator-owned protocol: every held-out problem, sampled
twice; generation and grading by the evaluator (see `briefing/evaluation.md`). The required
comparisons in every experiment are against the reference `l1` (the paper's released LCPO
checkpoints) and the eval-owned baselines `s1_budget` (budget forcing on the base model) and
`deepscaler_prompt_only` (budget stated in the prompt to the base model).

Running:
- `bash scripts/evaluate.sh` scores the development slice and writes `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` scores the held-out slice and writes
  `scoring/scores_test.json` (grader only).

## Primary: max_budget_512 (weight 0.175)

Accuracy under a very short maximum budget, where an uncontrolled reasoning model cannot
finish.
- **Benefit**: `budget_accuracy` (higher is better). The answer must appear within the first
  512 tokens.
- **Constraints** (lower is better):
  - `hard_violation_rate`: responses over 512 tokens.
  - `soft_violation_rate`: responses over 1012 tokens. Above 20% the experiment fails.
  - `mean_tokens`: capped at 1024.

## max_budget_1024 (weight 0.175)

Same as max_budget_512 at B = 1024.
- **Benefit**: `budget_accuracy` (higher is better).
- **Constraints** (lower is better): `hard_violation_rate`, `soft_violation_rate` (gate 20%),
  `mean_tokens`.

## max_budget_2048 (weight 0.175)

Same as max_budget_512 at B = 2048, a moderate budget.
- **Benefit**: `budget_accuracy` (higher is better).
- **Constraints** (lower is better): `hard_violation_rate`, `soft_violation_rate` (gate 20%),
  `mean_tokens`.

## max_budget_3600 (weight 0.175)

Same as max_budget_512 at B = 3600. This is the largest budget, where longer reasoning should
pay off.
- **Benefit**: `budget_accuracy` (higher is better).
- **Constraints** (lower is better): `hard_violation_rate`, `soft_violation_rate` (gate 20%),
  `mean_tokens`.

## exact_budget_1024 (weight 0.15)

Accuracy when asked to reason for exactly 1024 tokens.
- **Benefit**: `accuracy` (higher is better), on the whole response up to 2048 tokens.
- **Constraint**: `mean_abs_length_error_pct` (lower is better), the mean of |n − 1024| / 1024.
  Above 50% the experiment fails.

## exact_budget_2048 (weight 0.15)

Same as exact_budget_1024 at N = 2048.
- **Benefit**: `accuracy` (higher is better).
- **Constraint**: `mean_abs_length_error_pct` (lower is better). Above 50% the experiment fails.

## Rank

- In each experiment, each metric's improvement over `l1` is taken in its better direction and
  divided by its spread across attempts.
- Each improvement is multiplied by the metric's coefficient:
  - max experiments: `budget_accuracy` 1.0, `hard_violation_rate` 0.3,
    `soft_violation_rate` 0.2, `mean_tokens` 0.05;
  - exact experiments: `accuracy` 1.0, `mean_abs_length_error_pct` 0.6.
- Each experiment's sum is weighted by the experiment weight above.

A failed experiment counts with the worst value of every metric.
