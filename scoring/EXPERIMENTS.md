# Experiment Overview

## aime2025_short_512

This experiment tests the headline short-budget setting on a recent math-reasoning benchmark. It asks whether a submitted system can provide useful answers when the requested reasoning budget is very small, while still respecting that budget.

The comparison set includes an uncontrolled prompt-only baseline and an S1-style budget-forcing baseline, so improvements must preserve the length constraint rather than simply generate longer answers. The train/test split uses separate problem IDs, and the budget-aware accuracy metrics make long-output shortcuts visible directly in the score.

## aime2025_short_1024

This experiment tests whether the same system can use a larger but still constrained budget more effectively. The purpose is to measure the cost/accuracy trade-off rather than unconstrained task performance.

The comparison set again includes prompt-only and S1-style baselines to separate learned budget control from hard truncation or instruction-only prompting. The same budget-aware accuracy and underuse checks discourage methods that either exceed the cap for accuracy or collapse to extremely short answers.
