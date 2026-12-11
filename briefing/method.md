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
