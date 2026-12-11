> **Superseded (2026-12-11):** this describes the gym before hardening, which scored agent-written JSONL on AIME2025. The current evaluation is described in `briefing/evaluation.md` and `HARDENING.md`.

# Design Notes

## Checks Performed

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, `scoring/reference.json`, `scoring/TARGETS.md`, and `scoring/EXPERIMENTS.md`.
- Checked the paper context for the core claim: accuracy under user-specified reasoning-length budgets, with length adherence as the constraint.
- Confirmed the evaluators score JSONL artifacts from `outputs/` and do not import from `method/`.
- Ran `bash -n` on both train/test scripts.
- Grepped for train/test cross-imports, hardcoded method defaults, paper-agreement metric names, and early `scores_train.json` / `scores_test.json` stubs.

## Changes Made

- Replaced the visible hash-based train/test split with local per-slice split manifests:
  - `eval/train/split_ids.json`
  - `eval/test/split_ids.json`
- Removed the held-out evaluator's dependency on `scoring/scores_train.json`; `scripts/evaluate_test.sh` now scores methods directly from submitted `outputs/` artifacts.
- Added combined anti-shortcut metrics to both train and test evaluators:
  - `strict_budget_accuracy`: correct and within the requested maximum budget.
  - `soft_budget_accuracy`: correct and within the paper's 500-token soft tolerance.
  - `extreme_underuse_rate`: catches extremely short answer-only collapse.
- Updated `scoring/reference.json` so every active metric has `higher_is_better`, `coefficient`, and `description`.
- Updated `scoring/TARGETS.md` and `scoring/EXPERIMENTS.md` to document the combined benefit/constraint metrics and underuse check.

## Problems Fixed

- Fixed a test-slice leakage pattern: the previous train evaluator exposed the hash seed and split rule, making the held-out complement reconstructable from the public AIME file.
- Fixed a held-out scoring dependency: the test evaluator previously filtered methods through `scores_train.json`, which could make final held-out scoring depend on a visible-slice artifact instead of independently discovering submitted output artifacts.
- Fixed incomplete metric metadata in `reference.json`.
- Strengthened the metric set against long-output gaming by scoring correctness under budget directly rather than relying only on separate accuracy and violation metrics.

## Runtime Concerns For Runner Iteration

- The AIME2025 split is small: 15 examples per slice at each budget. Expect score variance; the train/test gap should be interpreted as a shortcut signal, not a precise leaderboard estimate.
- `extreme_underuse_rate` is intentionally a weak penalty. It may flag genuinely concise correct solutions, but it is included to make answer-only or memorized-output shortcuts visible.
- The split manifests require output records to include stable `id` and `dataset` fields. Existing method and baseline generators do this; new future methods must keep the same artifact schema.
- I did not run evaluators or experiments in this iteration by design, so the next runner should confirm that generated artifacts contain both train and test manifest IDs before relying on held-out scores.
