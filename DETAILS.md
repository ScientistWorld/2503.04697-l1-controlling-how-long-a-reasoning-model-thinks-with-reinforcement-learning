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

---

# Problem Definition

## Research Question

Reasoning language models often improve task accuracy by producing longer chain-of-thought outputs, but their output length is usually uncontrolled. The benchmark problem is to answer hard reasoning questions while respecting a user-specified token budget in the prompt.

## Why It Matters

Controllable reasoning length lets users trade off inference cost and accuracy predictably. A good system should avoid wasting tokens on easy problems and avoid stopping too early on hard problems.

## Success Criteria

A successful solution should produce correct final answers while keeping generated responses close to the requested budget. It should work at short budgets where uncontrolled reasoning models either ignore the request or lose accuracy under truncation.

---

# Paper's Method

## Key Contribution

The paper introduces Length Controlled Policy Optimization (LCPO), a reinforcement-learning method for training reasoning language models to satisfy prompt-specified reasoning-length constraints while preserving answer accuracy.

## Approach

LCPO augments each question with a target length instruction such as `Think for 1024 tokens.` or `Think for maximum 1024 tokens.` The model is optimized with GRPO using a rule-based correctness reward and a length reward. LCPO-Exact uses a reward proportional to correctness minus the absolute distance between generated length and target length. LCPO-Max uses a multiplicative correctness reward with a clipped soft penalty for exceeding the maximum budget, and can mix exact and maximum-budget prompts.

The official implementation is cloned in `method/l1`. Its `main_ppo.py` defines the GRPO training entry point and `RewardManager`; `math_reward.py` implements the length-aware reward variants. This benchmark uses the paper's released LCPO checkpoint for the first reproducible job and keeps the official training scripts available for larger follow-up runs.

## Main Claims

The central claim is that LCPO-trained models can trade accuracy against generation length through a prompt-specified budget, outperforming prompt-only or budget-forcing baselines at comparable token counts. Secondary claims are that the learned length control generalizes beyond the training distribution and that long-CoT models trained this way can become strong short-CoT reasoners.

---

# Evaluation

## Metrics

The primary benefit metric is answer accuracy: the percent of examples whose final extracted answer matches the ground truth. The key constraint metrics are mean generated tokens, mean absolute percentage length error, RMSE percentage length error, and soft violation rate. For maximum-budget runs, the evaluator treats a soft violation as generating more than 500 tokens over the requested maximum.

## Baselines and Targets

The benchmark compares submitted length-controlled systems against two reference behaviors: an instruction-only system that receives the same budget request, and a hard-budget system that forces an answer after the budget is exhausted. These baselines check whether improvements come from genuine budget-aware reasoning rather than simply generating longer outputs or truncating mid-solution.

## Evaluation Protocol

Evaluation reads JSONL generation artifacts from `outputs/`. Each record contains the question, ground truth answer, target token budget, generated response, extracted answer, and generated-token count. `scripts/evaluate.sh` calls only `eval/score_length_control.py` and writes `scoring/scores.json`; it does not import from `method/`.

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


---

# Reproduction Milestones

**Current: core_claim_plus**
