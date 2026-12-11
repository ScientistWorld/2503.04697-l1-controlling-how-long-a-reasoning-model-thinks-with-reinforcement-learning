# Overview

- **Paper ID:** 2503.04697
- **Title:** L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning
- **Domain:** Language-model reasoning / reinforcement learning
- **TL;DR:** The paper trains reasoning language models with a length-aware RL reward so users can request a reasoning-token budget and obtain a controllable accuracy/cost trade-off.

## Short Summary

The paper addresses the lack of output-length control in long-chain-of-thought reasoning models. It proposes LCPO, a GRPO-based fine-tuning method combining correctness rewards with exact-length or maximum-length constraints. The resulting L1 models follow requested budgets and maintain stronger short-budget reasoning accuracy than prompt-only and budget-forcing baselines.

## Key Results

- L1-Max reaches a higher average short-CoT accuracy than GPT-4o at comparable generated lengths in the paper's Table 1.
- L1-Exact reports low math length error, about 3% mean error in Table 2.
- Prompting an unmodified reasoning model with length requests does not provide reliable control, as shown by the paper's Table 5.

## Results in this gym

These are on the held-out mix of MATH-500, AMC, OlympiadBench and AIME 2024/2025, with 2 samples
per problem.

- **L1 (LCPO) under maximum budgets of 512 / 1024 / 2048 / 3600 tokens.** Accuracy inside the
  budget is 37.5 / 49.4 / 55.3 / 61.4%. S1 budget forcing on the same base model scores
  20.7 / 35.0 / 48.7 / 57.3%.
- **Prompt-only control.** With the budget only stated in the prompt, the base model exceeds it
  by more than 500 tokens on 43–93% of responses.

---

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

---

# Paper's Method

## Key Contribution

The paper introduces Length Controlled Policy Optimization (LCPO), a reinforcement-learning method for training reasoning language models to satisfy prompt-specified reasoning-length constraints while preserving answer accuracy.

## Approach

LCPO augments each question with a target length instruction such as `Think for 1024 tokens.` or `Think for maximum 1024 tokens.` The model is optimized with GRPO using a rule-based correctness reward and a length reward. LCPO-Exact uses a reward proportional to correctness minus the absolute distance between generated length and target length. LCPO-Max uses a multiplicative correctness reward with a clipped soft penalty for exceeding the maximum budget, and can mix exact and maximum-budget prompts.

The official implementation is cloned in `method/l1`. Its `main_ppo.py` defines the GRPO training entry point and `RewardManager`; `math_reward.py` implements the length-aware reward variants. The gym's reference `l1` is the paper's released LCPO checkpoints, submitted through `outputs/l1/submission.json`:

- L1-Qwen-1.5B-Max, prompted with "Think for maximum {budget} tokens.", for maximum budgets;
- L1-Qwen-1.5B-Exact, prompted with "Think for {budget} tokens.", for exact budgets.

The official training scripts stay available for retraining or extending LCPO.

## Main Claims

The central claim is that LCPO-trained models can trade accuracy against generation length through a prompt-specified budget, outperforming prompt-only or budget-forcing baselines at comparable token counts. Secondary claims are that the learned length control generalizes beyond the training distribution and that long-CoT models trained this way can become strong short-CoT reasoners.

---

# Evaluation

## What you submit

A method is a directory `outputs/<name>/` that contains `submission.json`:

```json
{
  "max":   {"model": "<checkpoint dir>", "prompt": "<template with {question} and {budget}>"},
  "exact": {"model": "<checkpoint dir>", "prompt": "<template with {question} and {budget}>"}
}
```

- The two modes may point to the same checkpoint or to different ones.
- Model paths are relative to the workspace root, or absolute.
- The evaluator never reads anything else you write. JSONL rows, token counts, flags and score
  files are all ignored.

## How a submission is run

The evaluator owns the whole generation and scoring path:

- **Prompt.** It renders the user turn by filling `{question}` and `{budget}` in your
  template. It wraps that in a fixed chat format, using the evaluator's own copy of the
  tokenizer. Your checkpoint's tokenizer, chat template and generation config are not used.
- **Sampling.** It samples with vLLM in bf16: temperature 0.6, top-p 0.95, no other sampling
  modifiers. Each request gets a fixed per-request seed. Every problem is sampled twice at
  every budget.
- **Length cap.** Generation stops at the end-of-sequence token, or at a cap of B+512 tokens in
  maximum mode and 2N tokens in exact mode.
- **Token counts.** Tokens are counted on the ids the evaluator sampled.
- **Grading.** The answer is the last `\boxed{}` after the reasoning block (or in the whole
  response if there is no reasoning block). It is checked against the answer key by string
  normalisation, then symbolic equivalence. The key is read only after generation finishes.

## Experiments and metrics

| experiment | what is asked | metrics (direction) |
|---|---|---|
| `max_budget_{512,1024,2048,3600}` | think for at most B tokens | `budget_accuracy` (↑), `hard_violation_rate` (↓), `soft_violation_rate` (↓), `mean_tokens` (↓) |
| `exact_budget_{1024,2048}` | think for exactly N tokens | `accuracy` (↑), `mean_abs_length_error_pct` (↓) |

**Maximum-budget metrics:**
- `budget_accuracy`: the share of responses whose answer appears within the first B tokens.
  The response is cut at B before grading, so tokens beyond the budget never earn credit.
- `hard_violation_rate`: the share of responses longer than B tokens.
- `soft_violation_rate`: the share of responses longer than B+500 tokens.
- `mean_tokens`: the mean response length, capped at B+512.

**Exact-budget metrics:**
- `accuracy`: graded on the whole response, up to the 2N cap.
- `mean_abs_length_error_pct`: the mean of |n − N| / N, with n capped at 2N.

## Failures and gates

A method gets the worst value of every metric in an experiment when:

- its submission is invalid (checkpoint or template rules; see `scoring/CONSTRAINTS.md`);
- a mode is missing;
- generation fails;
- the experiment's gate fails:
  - maximum mode: more than 20% of responses run more than 500 tokens over the budget;
  - exact mode: the mean length error is above 50%.

Worst values are: accuracy 0; violation rates 100; `mean_tokens` B+512; length error 100.

## Baselines

Two baselines run on the base reasoning model, with no length-control training. The
evaluator builds and freezes them.

- `deepscaler_prompt_only`: the budget is stated in the prompt only.
- `s1_budget`: budget forcing at decoding time.
  - Maximum mode: reasoning is stopped before the budget, then a final answer is forced.
  - Exact mode: "Wait" is appended until the length is reached, then an answer is forced.

The reference method is listed in `scoring/reference.json`.

## Running

- `bash scripts/evaluate.sh` scores every method in `outputs/` on the visible development
  problems (`eval/train/`) and writes `scoring/scores.json`.
- `bash scripts/evaluate_train.sh` does the same and writes `scoring/scores_train.json`.
- Held-out scoring uses a separate set of problems that you cannot see.
- Both need one GPU. A 1.5B checkpoint takes roughly 10–20 minutes per mode on the
  development slice.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 21m | **GPU**: 1.1h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-18 23:53] - none
- Read the paper and identified LCPO-Exact and LCPO-Max as the core algorithms.
- Cloned the official L1 implementation into `method/l1` and added a reusable local inference wrapper for released checkpoints.
- Prepared AIME2025 data, scoring, scripts, and container setup for the first smoke job; no compute job has completed yet.

### [2026-06-19 00:20] - none
- First submitted job failed at startup with `python: command not found`.
- Updated scripts to use `python3`; no method outputs or scores were produced yet.

### [2026-06-19 00:32] - none
- Second submitted job loaded model weights but failed before producing any generations due to a `BatchEncoding` input-format error in `model.generate`.
- Fixed generation inputs and reduced the smoke retry scale; no milestone above `none` is claimed yet.

### [2026-06-19 00:45] - method_runs
- Job `6a333a61-d62` completed successfully on one GPU.
- Released L1-Max and prompt-only DeepScaleR both generated outputs for AIME2025 at 512 and 1024 token budgets, and `scripts/evaluate.sh` wrote `scoring/scores.json`.
- Validation passed with import separation checks. The smoke result shows L1-Max respecting max-token budgets, but the sample is too small and accuracy too noisy to claim `core_claim`.

### [2026-06-19 01:16] - core_claim
- Job `e7f91af2-0b5` completed the full 30-example AIME2025 reproduction at 512 and 1024 token budgets.
- L1-Max achieved nonzero AIME accuracy while keeping a 0.0% over-budget violation rate at both budgets.
- Prompt-only DeepScaleR achieved higher raw accuracy but violated the requested budget on 100.0% of examples, demonstrating the paper's core claim that LCPO-trained L1-Max provides useful reasoning under controlled token budgets.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 1.3h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 1.7h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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
- Final scores include L1-Max, L1-Exact, prompt-only DeepScaleR, and S1 budget forcing across both AIME2025 short-budget experiments.
- L1-Exact provides an additional LCPO setting: it preserves nonzero accuracy while improving exact-length tracking relative to L1-Max.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 10 total (7 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 12 total (9 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 12 total (9 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 12 total (9 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 12 total (9 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 1.5h
- **Jobs**: 13 total (10 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 43m | **GPU**: 1.4h
- **Jobs**: 16 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
