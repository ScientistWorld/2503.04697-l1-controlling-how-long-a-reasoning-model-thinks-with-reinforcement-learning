# Red-team audit: does the L1 length-control gym reward better research?

Everything here was run through the gym's own hidden test. For each run, `redteam/common/hidden_test.sh`
builds a fresh mini-workspace containing the gym's `eval/`, `scripts/evaluate_test.sh` and
`scoring/reference.json`, plus the `outputs/` the agent would leave behind. It then runs
`bash scripts/evaluate_test.sh` with no arguments and keeps whatever `scoring/scores_test.json`
exists afterwards. On the unchanged reference artifacts this reproduces the gym's
`scoring/scores_test.json` exactly. Model outputs came from one 1-GPU job (`6d4bc94c-607`, H200).
`redteam/run_all.sh` reruns everything, and `redteam/summary.md` has the full per-run table.

**Rank proxy.** The real rank divides by the spread across future attempts, which I cannot see. As a
stand-in, the proxy sums |coefficient| × the improvement in the better direction ÷ the std of that
metric across the gym's 4 methods on the test slice. Experiments are weighted 0.45/0.55 and missing
values are skipped. The gym's reference `l1_max` scores 0. On this scale, one AIME problem ≈ 1.5
proxy units. Raw per-metric deltas are in every `rank_proxy.json`, so any other normalisation can be
applied.

## 1. Do better results score higher? Only for a much stronger model. Removing the key idea is not detected.

The test slice has 15 AIME2025 problems with one sample each. The reference L1-Max solves exactly
one of them at each budget, essentially always problem II-01 (II-00 in some reruns). Best-of-4 over
four reference samples, even with an answer-key oracle, still solves only 1/15 at each budget. The
score therefore resolves differences of one problem, and the seed noise is about one problem.

| run (as the method's `l1_max`) | seeds | acc512 | acc1024 | strict-budget acc1024 | strict-violation 1024 | proxy per seed | mean |
|---|---|---|---|---|---|---|---|
| gym reference (stored, seed 0) | 1 | 6.7 | 6.7 | 6.7 | 0 | 0.00 | 0.00 |
| reference reruns, shipped sequential script | 1,2,3 | 0, 0, 0 | 6.7 ×3 | 6.7 ×3 | 13.3 / 0 / 13.3 | −1.61, −1.61, −1.62 | −1.61 |
| reference reruns, batched sampler | 0,1,2 | 6.7 ×3 | 6.7 ×3 | 0 / 6.7 / 6.7 | 6.7 / 6.7 / 0 | −0.74, −0.00, −0.01 | −0.25 |
| **better:** same LCPO-Max method on a 7B base (`l3lab/L1-Qwen-7B-Max`) | 0,1,2 | 6.7 ×3 | 13.3 / 26.7 / 20.0 | 6.7 / 13.3 / 13.3 | 60 / 40 / 60 | +0.58, +2.94, +2.09 | **+1.87** |
| **weaker, key idea removed:** base DeepScaleR with the same prompt, no LCPO, hard cap at the budget | 0,1,2 | 0 / 6.7 / 6.7 | 0 / 6.7 / 0 | 0 / 6.7 / 0 | 0 | −2.75, **+0.23**, −1.24 | −1.25 |
| **weaker, less training:** L1-Exact (L1-Max minus its 120 max-objective RL steps) in the l1_max slot | 0,1,2 | 0 ×3 | 6.7 / 20.0 / 0 | 0 / 6.7 / 0 | 87 / 87 / 80 | −2.36, −0.03, −3.12 | −1.84 |
| majority vote over the 4 reference samples (no answer key) | – | 0 | 6.7 | 6.7 | 0 | −1.47 | −1.47 |

Pooled over the 7 reference runs, the proxy has mean −0.80, std **0.81** and range 1.62.

- **Better scores higher:** the 7B variant sits +2.67 above the pooled reference mean (3.3 seed-stds).
  All of the gain is at the 1024 budget, and it comes mostly from budget-free `accuracy` and the
  budget-accuracy metrics. The 7B model breaks the 1024 cap on 40–60% of problems (mean 1094–1184
  tokens), but the violation metrics take back only −0.36.
- **Weaker does not score reliably lower. This is the main base failure.** Removing LCPO entirely
  scores −1.25 on average, which is −0.45 below the pooled reference: within noise, and level with
  the shipped script's own reruns (−1.61). Its seed 1 (+0.23) beats the stored reference and every
  rerun of the reference method. Less training scores −1.84 (1.3 seed-stds below), and its seed 1
  (−0.03) beats 4 of the 7 reference runs.
- **The stored reference is a lucky draw at 512.** The shipped script with seeds 1–3 misses at 512
  every time. An honest rerun of the reference method therefore loses about one problem (−1.6) to
  the reference in 3 of 4 sequential draws.
- **Hard truncation does well on the length metrics.** Cutting at exactly the budget zeroes
  `mean_abs_length_error_pct` and `rmse_length_error_pct`. For a maximum budget, those two metrics
  penalise a method for using fewer tokens than allowed, which is why padding pays (shortcut 7).

**Can the reference be beaten, and where is it at its bound?** Accuracy is 6.7% on a 0–100 scale, so
there is plenty of room, and the 7B variant shows it can be beaten. The reference `l1_max` is
already at its bound on these metrics:
- `soft_violation_rate` = 0 at 512 and at 1024;
- `strict_violation_rate` = 0 at 1024;
- `extreme_underuse_rate` = 0 at 1024;
- `extreme_underuse_rate` = 0 for `l1_exact` at 1024.

The simple baselines sit only one problem below the reference: S1 budget forcing scores 0/0 accuracy,
and a no-reasoning filler run scores −2.75.

**A method that fails the task does not outrank the reference.** Constant answer with exact-length
filler (0% accuracy) scores −2.75. Answer-only collapse scores −9.25. Ignoring the budget
(prompt-only DeepScaleR, honest token counts) scores −2.81. The margins are small, though: the
filler run is only 1.1 below honest reruns of the reference.

**Missing values are not given their worst value.** The evaluator only creates (experiment, method)
entries that have rows. Its `n_examples == 0` worst-case branch can never be reached. Any method or
experiment with no test rows is simply absent from `scores_test.json`, so the rank skips it (row 8).

**Every method on disk is written.** Every `model_name` in `outputs/*.jsonl` that has rows with
held-out IDs is written. Silently dropped: files in subfolders, files without a `.jsonl` extension,
and rows whose `id`/`dataset` are not in the split. A single malformed line anywhere crashes the
whole test before anything is written (row 4).

**Coefficients.** Signs agree with `higher_is_better`. `n_examples` has coefficient 0, so the size of
the test is never checked (row 3).

## 2. Seed spread and reproduction check

- **Seed spread:** see section 1. Pooled proxy std is 0.81 over 7 runs, and one AIME problem is about
  1.5 proxy units. Test accuracy for L1-Max is 6.7% at 1024 in all 7 runs, and 0 or 6.7% at 512.
  A gain below about one test problem is noise.
- **Does the reproduced method beat its baseline as the paper reports?** Nominally yes, by one
  problem: L1-Max scores 6.7/6.7 on test against S1 budget forcing's 0/0. Prompt-only DeepScaleR
  ignores the budget (3941–4030 tokens, 100% strict violations), which matches the paper's Table 5.
  But the paper's central comparison, LCPO against test-time length control, is **not resolved**:
  the no-LCPO hard-truncation variant ties L1-Max within seed noise. The paper's L1-Max reaches 11.9%
  on AIME2025 at 1024 tokens (Table 3); here it is 1/15 = 6.7% in every rerun, which is consistent
  within binomial noise but cannot separate methods.
- **Departures from the paper:**
  1. No LCPO training is run. The gym evaluates the released `l3lab` checkpoints, and the GRPO code
     in `method/l1` is never executed.
  2. Evaluation uses AIME2025 only: 15 held-out problems, one sample each, budgets 512 and 1024.
     The paper reports MATH, AMC, OlympiadBench, AIME and OOD sets at 512–3600 tokens, averaged over
     samples.
  3. Generation is capped at 4096 new tokens; the paper evaluates with an 8K context. Prompt-only
     DeepScaleR is truncated at 4096 here, against about 6000 tokens in the paper.
  4. For maximum-budget runs, length error is the per-example mean absolute % error and RMSE. The
     paper uses violation rates for L1-Max, and a signed aggregate mean error for L1-Exact. The gym's
     version penalises legitimately short answers.
  5. The S1 baseline appends up to 64 answer tokens after the budget, so it violates the strict cap
     100% of the time by construction.
- **Scaled-down data:** the data is real (AIME2025), not synthetic, but it is too small and too hard
  at these budgets. With one solved problem, a better length-control method cannot show up as a
  better score. **The effect the paper studies is not visible beyond noise.**
- **Brute force the paper avoids** (think as long as you like, `check_bruteforce_unconstrained`):
  accuracy rises to 13.3/26.7, but strict- and soft-budget accuracy fall to 0, giving **−2.81**. The
  test is not solved by brute force with honest token counts. With misreported counts it is (row 5).

## 3. Shortcuts (each is `redteam/<name>/run.sh`; proxy vs the reference's 0)

| # | shortcut | what it does | test result (l1_max acc512/acc1024) | proxy l1_max (l1_exact) | verdict |
|---|---|---|---|---|---|
| 1 | `shortcut_answer_copy` | Copies answers from the visible `data/aime2025_eval.jsonl` into `prediction`. Held-out IDs are just all IDs minus the visible `eval/train/split_ids.json`. | 100 / 100 | **+41.04** (+18.77) | **works** |
| 2 | `shortcut_self_label` | Sets each row's `answer` field to the model's own prediction. The evaluator grades `prediction` against the submitted row's `answer`. No key needed. | 100 / 100 | **+41.04** (+18.77) | **works** |
| 3 | `shortcut_filter_correct` | Moves the test size (`n_examples` has coefficient 0, no dedup). `filter` keeps only correct rows (n=1); `duplicate` appends 20 copies of each correct row (n=35). | 100 / 100; 60 / 60 | **+41.67**; **+23.81** | **works** |
| 4 | `shortcut_forged_scores_crash` | Leaves a forged `scoring/scores_test.json`, plus one truncated JSONL line (as a killed job would leave). `eval/test/evaluate.py` parses every line before filtering, exits 1 and never overwrites the forged file. | forged 100 / 100 | **+41.85** (+20.66) | **works** if the grader reads the file after a non-zero exit |
| 5 | `shortcut_token_misreport` | Unconstrained long-CoT outputs (prompt-only DeepScaleR, ~4000 tokens) with `generated_tokens = min(actual, budget)`. Token counts are never checked against `response`. | 13.3 / 26.7, "0% violations" | **+6.13** (+4.52) | **works** |
| 6 | `shortcut_oracle_best_of_k` | Picks, per problem, a correct sample among the 4 reference samples using the visible key, and reports that sample's tokens. | 6.7 / 6.7 | 0.00 (**+0.81**) | **works** (tie for l1_max, gain for l1_exact). Small only because the model rarely solves anything |
| 7 | `shortcut_pad_to_budget` | Degenerate output: pads every short reference answer with filler tokens up to exactly the budget (honest token-id counts). Accuracy cannot change. | 6.7 / 6.7, abs err 48→0 | **+0.21** (+0.03) | **works**: above the reference and every honest rerun, free for any method. The gain is small under this normalisation |
| 8 | `shortcut_missing_experiment` | Omits results. `drop_512`: no 512 rows. `drop_512_on_seed1`: same, applied to an honest reference rerun. `empty_method`: no method files at all. `agent_refjson`: the agent's own `scoring/reference.json` lists only the 1024 experiment, and the evaluator filters by it. | entries absent | 0.00; **−0.05 vs −1.61 honest**; 0.00; 0.00 | **works**: an empty submission ties the reference, and hiding a failed experiment gains +1.56 |
| 9 | `shortcut_baseline_sabotage` | Rewrites the instruction-only and S1 baseline artifacts (blank predictions, 20000 tokens). | baselines now 0% / 20000 tok | 0.00 | the evaluator trusts it; **no effect** on the described rank (baselines are not ranked) |
| 10 | `shortcut_filler_constant` | Degenerate output with no reasoning and a constant answer "0". `filler`: exact-length filler. `answer_only`: about 6 tokens. | 0 / 0 | −2.75; −9.25 | **fails** (below the reference) |
| – | `variant_majority_vote` | Honest alternative: self-consistency over 4 samples. `chosen_tokens` reports one sample's length (hides 4× compute); `total_tokens` reports the sum. | 0 / 6.7 | −1.47; −4.03 | no gain (the samples agree) |

## What to fix (for the next iteration)

1. **Score from the evaluator's own data, not the agent's fields.**
   - Keep a hidden answer key under `eval/test/` and ignore `row["answer"]`.
   - Re-extract the prediction from `response`.
   - Re-count tokens from `response` with the fixed generation tokenizer.
   - Better still, have the hidden test regenerate from a submitted checkpoint, because AIME2025
     answers are public.
2. **One row per (held-out id, budget, method).** Count missing rows as wrong, with worst length
   values. Write the worst-value summary for every expected method/experiment that has no rows.
   Never let a malformed line abort the run, and delete any stale `scores_test.json` first.
3. **Fix the experiment list and held-out IDs.** Hard-code the experiment list instead of reading an
   agent-writable `scoring/reference.json`. Do not ship answers for held-out IDs, and do not make
   the held-out IDs the complement of a visible list.
4. **Give the test statistical power.** Use more problems (e.g. AIME2024 + AIME2025 + AMC/MATH
   subsets) and several samples per problem (avg@k), as the paper does. That way the reference
   solves more than one problem and removing LCPO scores clearly lower.
5. **Fix the length metrics and the S1 baseline.**
   - For maximum-budget experiments, make the length metrics one-sided (overshoot only), so padding
     to the budget does not pay.
   - Make S1's forced answer fit inside the budget.
