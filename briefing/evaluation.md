# Evaluation

## Metrics

The primary benefit metric is answer accuracy: the percent of examples whose final extracted answer matches the ground truth. The key constraint metrics are mean generated tokens, mean absolute percentage length error, RMSE percentage length error, and soft violation rate. For maximum-budget runs, the evaluator treats a soft violation as generating more than 500 tokens over the requested maximum.

## Baselines and Targets

The paper compares length-controlled models against unmodified reasoning models prompted with length instructions and against S1-style budget forcing. The minimum benchmark here compares a released length-controlled checkpoint to an unmodified DeepScaleR reasoning checkpoint under the same prompts and decoding settings.

## Evaluation Protocol

Evaluation reads JSONL generation artifacts from `outputs/`. Each record contains the question, ground truth answer, target token budget, generated response, extracted answer, and generated-token count. `scripts/evaluate.sh` calls only `eval/score_length_control.py` and writes `scoring/scores.json`; it does not import from `method/`.
