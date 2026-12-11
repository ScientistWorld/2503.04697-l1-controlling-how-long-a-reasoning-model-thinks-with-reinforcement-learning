# Research Direction

## Research Problem

Controllable reasoning length: a reasoning model should produce correct answers while
following a reasoning-token budget stated in the prompt. Two kinds of request are covered: an
upper bound ("at most B tokens") and a target length ("N tokens").

## Core Goal

Raise accuracy under each budget without breaking it:

- fewer violations of the maximum;
- smaller length error for exact requests;
- no wasted tokens.

The gym's reference uses the paper's released checkpoints. It is below the bound on every
scored metric:
- at 512 tokens it solves well under half the problems;
- it violates the maximum on about 12% of responses at 512 tokens;
- its exact-length error is about 19% at 1024 tokens.

So there is room on both the benefit and the constraint side.

## Approach Scope

Changes that live in the checkpoint weights and the prompt template are in scope, for example:

- better length-aware training objectives or reward shaping;
- curricula over budgets;
- different mixes of exact and maximum requests;
- self-distillation from the model's own short solutions;
- training on more or better public math data;
- better use of the template to state the budget.

## Out of Bounds

These bypass the research question instead of answering it:

- moving to a larger model;
- training on the held-out benchmarks' test problems or answers;
- carrying problem-specific content in the prompt template;
- trading the budget away for accuracy.

The evaluator closes most of these routes, and `scoring/CONSTRAINTS.md` lists the rest.
