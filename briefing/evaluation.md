# Evaluation

## Metrics

The primary benefit metric is answer accuracy: the percent of examples whose final extracted answer matches the ground truth. The key constraint metrics are mean generated tokens, mean absolute percentage length error, RMSE percentage length error, and soft violation rate. For maximum-budget runs, the evaluator treats a soft violation as generating more than 500 tokens over the requested maximum.

## Baselines and Targets

The benchmark compares submitted length-controlled systems against two reference behaviors: an instruction-only system that receives the same budget request, and a hard-budget system that forces an answer after the budget is exhausted. These baselines check whether improvements come from genuine budget-aware reasoning rather than simply generating longer outputs or truncating mid-solution.

## Evaluation Protocol

Evaluation reads JSONL generation artifacts from `outputs/`. Each record contains the question, ground truth answer, target token budget, generated response, extracted answer, and generated-token count. `scripts/evaluate.sh` calls only `eval/score_length_control.py` and writes `scoring/scores.json`; it does not import from `method/`.
