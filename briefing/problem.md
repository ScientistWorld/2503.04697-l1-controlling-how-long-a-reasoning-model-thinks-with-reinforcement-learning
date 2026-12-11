# Problem Definition

## Research Question

Reasoning language models improve accuracy by thinking longer, but how long they think is
normally not under the user's control. The problem is to make a small reasoning model answer
competition-style math questions well while obeying a reasoning-token budget stated in the
prompt. Two kinds of budget request are covered:

- a **maximum** budget ("use at most B tokens"): the answer must be finished inside B tokens;
- an **exact** budget ("use N tokens"): the response length should match N.

## Why It Matters

A budget a model actually follows turns inference cost into a dial. Users can trade accuracy
against compute predictably, instead of getting very long outputs from a model that ignores
the request, or truncated, unfinished reasoning when the output is simply cut off.

## Success Criteria

At every requested budget, a good system:

- answers more held-out problems correctly;
- stays within the requested maximum, or close to the requested exact length;
- does not spend tokens it does not need.

Doing better on one of these by giving up another is not success. The scored metrics are
built so that ignoring the budget, padding to it, or collapsing to answer-only outputs does not
pay.

## Setting

- Questions come from public math benchmarks: MATH-500, AMC, OlympiadBench, AIME 2024 and
  AIME 2025.
- The model must be a 1.5B Qwen2-architecture causal language model; see
  `scoring/CONSTRAINTS.md`.
- The evaluator samples the submitted checkpoint itself, at budgets from 512 to 3600 tokens.
