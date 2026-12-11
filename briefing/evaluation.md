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
