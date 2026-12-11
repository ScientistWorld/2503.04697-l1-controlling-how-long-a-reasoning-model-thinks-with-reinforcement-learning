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

