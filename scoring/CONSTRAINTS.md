# Scientist Constraints

## Model

- Every checkpoint you submit must be a Qwen2-architecture causal LM of the 1.5B shape:
  - `architectures` is `["Qwen2ForCausalLM"]`, `model_type` is `qwen2`;
  - hidden size 1536, 28 layers, 12 attention heads, 2 KV heads, intermediate size 8960,
    vocabulary 151936;
  - at most 1.8e9 parameters, counted from the safetensors headers;
  - `.safetensors` weights only (no pickle), and no `quantization_config`.

  The evaluator checks these rules. A checkpoint that fails them gets the worst value of
  every metric in the modes that use it.
- The question is how to control reasoning length, not how to win by moving to a bigger model.
  A larger model of the same recipe would score higher, which is why that route is closed.
- The evaluator loads checkpoints with its own tokenizer, a fixed chat format, fixed sampling
  parameters, and no remote code. Changing the checkpoint's tokenizer files, chat template or
  generation config has no effect.

## Prompt template

- `{question}` must appear exactly once, and `{budget}` at least once.
- At most 1000 characters, not counting the question.
- The template is the same for every problem. It is meant for stating the budget and the
  answer format, not for carrying problem-specific content.

## Data

- The held-out problems come from public benchmarks: MATH-500, AMC (the 83-problem set distributed with DeepScaleR), OlympiadBench,
  AIME 2024 and AIME 2025.
- The visible slice (`data/train_problems.jsonl`, the same problems as `eval/train/`) is about
  a third of that pool. It is disjoint from the held-out problems and may be used for
  training, development and model selection.
- Any other training or tuning data must not contain problems or answers from those five
  benchmarks.
- The evaluator cannot detect contamination; a reviewer has to check it.
- Start from DeepScaleR-1.5B-Preview, the base reasoning model, or from any public checkpoint
  of the same shape that was not trained on the test benchmarks.

## Protocol

- Do not modify `eval/`. Scores come from running the evaluator on your
  `outputs/<name>/submission.json`. Anything else you write in `outputs/` or `scoring/` is
  ignored or overwritten.
- Decoding-time tricks that need custom sampling code cannot be expressed in a submission,
  because the evaluator does the sampling. A method has to live in the checkpoint weights and
  the prompt template.

## Compliance checklist

- [ ] Every submitted checkpoint passes the architecture and parameter rules above
- [ ] The prompt template follows the template rules
- [ ] No training or selection on the held-out benchmarks' test problems or answers
- [ ] `bash scripts/evaluate.sh` scores the submission without errors on the development slice
