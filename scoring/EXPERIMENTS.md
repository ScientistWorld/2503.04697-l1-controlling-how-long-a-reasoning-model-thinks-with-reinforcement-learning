# Experiment Overview

Every experiment uses the same pool of problems, drawn from five public math benchmarks
(MATH-500, AMC, OlympiadBench, AIME 2024, AIME 2025). Each problem is sampled twice. The
evaluator generates the responses itself from the submitted checkpoint and prompt template.
Each experiment is compared against two eval-owned baselines on the same base model: one that
only states the budget in the prompt, and one that enforces the budget at decoding time.

## max_budget_512, max_budget_1024, max_budget_2048, max_budget_3600

These ask whether a system can solve problems when told to use **at most** B reasoning
tokens. The four budgets range from far below the base model's natural reasoning length to
about half of it, so together they trace the accuracy-versus-cost curve.

- **Benefit (`budget_accuracy`):** only an answer that is finished inside the budget counts.
  Thinking past the limit never buys accuracy.
- **Constraint (`hard_violation_rate`, `soft_violation_rate`):** how often the limit is
  exceeded at all, and by more than 500 tokens.
- **Constraint (`mean_tokens`):** how much of the budget is spent.

A system that ignores the budget fails the soft-violation gate and gets the worst value of
every metric.

## exact_budget_1024, exact_budget_2048

These ask whether a system can make its reasoning a requested length N while still answering
correctly.

- **Benefit (`accuracy`):** accuracy on the whole response.
- **Constraint (`mean_abs_length_error_pct`):** how closely the length follows the request.

A system whose lengths are unrelated to the request (mean error above 50%) gets the worst
value of every metric. Answer-only collapse and endless rambling both show up as length
error.
