# Scientist Constraints

## Model Scale

Submissions must use a causal language model no larger than the 1.5B-parameter Qwen/DeepSeek family used by the paper's main experiments. The benchmark is about controlling reasoning length, not winning by moving to a larger model.

## Data

Training or tuning must use the provided math-reasoning data and public math QA data already represented by this environment. AIME2025 examples in `data/aime2025_eval.jsonl` are evaluation-only and must not be used for training or hyperparameter selection.

## Evaluation Protocol

Generated artifacts must keep the JSONL fields expected by `eval/score_length_control.py`. The evaluator must not be modified to call a method implementation or regenerate answers during scoring.

## Compliance Checklist

- [ ] Model has no more than 1.5B parameters
- [ ] AIME2025 evaluation examples are not used for training or tuning
- [ ] Outputs include generated-token counts from the tokenizer used for generation
- [ ] `scripts/evaluate.sh` reads artifacts from `outputs/` and writes `scoring/scores.json`
