# L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.04697"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.04697-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.04697](https://arxiv.org/abs/2503.04697) |
|:---|:---|
| **Domain** | Language-model reasoning / reinforcement learning |
| **TL;DR** | The paper trains reasoning language models with a length-aware RL reward so users can request a reasoning-token budget and obtain a controllable accuracy/cost trade-off. |

## Summary

The paper addresses the lack of output-length control in long-chain-of-thought reasoning models. It proposes LCPO, a GRPO-based fine-tuning method combining correctness rewards with exact-length or maximum-length constraints. The resulting L1 models follow requested budgets and maintain stronger short-budget reasoning accuracy than prompt-only and budget-forcing baselines.

## Problem

Reasoning language models often improve task accuracy by producing longer chain-of-thought outputs, but their output length is usually uncontrolled. The benchmark problem is to answer hard reasoning questions while respecting a user-specified token budget in the prompt.

## The paper's method

The paper introduces Length Controlled Policy Optimization (LCPO), a reinforcement-learning method for training reasoning language models to satisfy prompt-specified reasoning-length constraints while preserving answer accuracy.

## Key results of the paper

- L1-Max reaches a higher average short-CoT accuracy than GPT-4o at comparable generated lengths in the paper's Table 1.
- L1-Exact reports low math length error, about 3% mean error in Table 2.
- Prompting an unmodified reasoning model with length requests does not provide reliable control, as shown by the paper's Table 5.

## Run it

```bash
pip install sciworld
sw research 2503.04697 --mode innovate --agent claude-code
sw evaluate 2503.04697
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

