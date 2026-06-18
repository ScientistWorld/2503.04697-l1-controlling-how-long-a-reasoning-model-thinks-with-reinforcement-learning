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
