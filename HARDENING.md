# Hardening report: making the L1 length-control gym's test reward science

Paper: *L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning*
(2503.04697). Input: `REDTEAM.md` (no `REVIEW.md` existed).

The red team found that the old hidden test could not tell better from worse. It had two
underlying problems:

- **Scored agent-written numbers.** It scored JSONL rows the agent wrote: predictions, answers,
  token counts.
- **Too small to resolve anything.** It had 15 AIME2025 problems with one sample each, and the
  reference solved one problem.

Patching the row checks would not have fixed either problem, so the evaluation was redesigned.
All numbers below come from jobs `43203ca2-934` (reference, baselines, variants) and
`cc99303f-9a6` (seed rerun, template rules, 7B diagnostic) on one H200 / H100 GPU.

## 1. What changed

| | before | after |
|---|---|---|
| **what a method submits** | JSONL rows with response, prediction, answer, token count | `outputs/<name>/submission.json`: a checkpoint dir and a prompt template for each mode (`max`, `exact`) |
| **who generates** | the method | the evaluator (`eval/test/vllm_worker.py`, see below) |
| **who grades** | prediction compared against the row's own `answer` field | the evaluator re-extracts the answer from the token ids it sampled, using the paper's DeepScaleR/L1 grader. The answer key lives in `eval/test/answers.jsonl` and is loaded only after generation |
| **held-out data** | 15 AIME2025 problems, the complement of a visible id list; answers public in `data/` | 876 problems from MATH-500 / AMC / OlympiadBench / AIME 2024 / AIME 2025, split by a fixed seed. Only `eval/test/` holds them. 3 problems that overlap LCPO training data were dropped |
| **samples** | 1 per problem | 2 per problem, so 1,752 scored responses per experiment |
| **experiments** | `aime2025_short_{512,1024}` | `max_budget_{512,1024,2048,3600}` and `exact_budget_{1024,2048}`, the paper's Figure 2 budgets and both LCPO modes |
| **max-mode accuracy** | accuracy over the full response | `budget_accuracy`: the answer must appear within the first B tokens |
| **max-mode length metrics** | two-sided % error, which rewards padding | `hard_violation_rate`, `soft_violation_rate` (B+500, the paper's) and `mean_tokens`, all one-sided |
| **constraint failure** | none | max: soft violations > 20%; exact: mean error > 50%. Failing scores the worst value of every metric |
| **failed or invalid run** | entry absent, so the rank skips it | worst value of every metric in every affected experiment |
| **baselines** | agent-written artifacts | eval-owned S1 budget forcing and prompt-only runs on DeepScaleR-1.5B. Built once and frozen in `eval/*/baselines/` with a fingerprint; rebuilt only if the fingerprint mismatches |
| **experiment list** | read from the agent-writable `scoring/reference.json` | hard-coded in the evaluator |
| **model size** | unchecked | Qwen2-1.5B shape, ≤1.8e9 parameters counted from the safetensors headers, no quantization, safetensors only |
| **wall-clock** | none in the scored path | none: no time limits or time-based metrics |

**How the evaluator generates:**
- vLLM 0.8.5, V0 engine, bf16.
- The evaluator's own tokenizer and a fixed chat format. The checkpoint's chat template and
  `generation_config` are ignored.
- Temperature 0.6, top-p 0.95, a fixed per-request seed, explicit stop tokens.
- Caps of B+512 tokens in max mode and 2N tokens in exact mode.
- Tokens are counted on the sampled ids.

**What I removed because it carried test answers:**
- `data/aime2025_eval.jsonl` and the AIME2025 fetch;
- `eval/{train,test}/split_ids.json`;
- the old row-based scorer;
- the L1 repo's `deepscaler/data/test/*` copies;
- the red team's `redteam/**/*.jsonl` outputs.

`eval/test/build_split.py` records how the split was built.

**Other robustness fixes:**
- The vLLM worker sizes its memory from the device's *free* memory and retries up to 3 times.
  One job shared a GPU with another process, ran out of memory, and every method was scored as
  failed.
- `scripts/run.sh` refuses to store a reference run in which `l1` or a baseline failed to
  generate (`scripts/check_reference.py`).

## 2. Reference score before and after

| | before (old test) | after: held-out (876 problems × 2) | after: visible dev slice (439 × 2) | paper, Fig. 2 pooled over the same mix |
|---|---|---|---|---|
| L1-Max @512 | acc 6.7 (1/15) | budget_acc 37.5, hard viol 11.6%, soft 1.7% | 36.7 | 38.6 |
| L1-Max @1024 | acc 6.7 (1/15) | 49.4, 14.2%, 2.6% | 50.1 | 52.4 |
| L1-Max @2048 | – | 55.3, 2.3%, 0.5% | 56.9 | 56.5 |
| L1-Max @3600 | – | 61.4, 1.9%, 0.4% | 59.7 | 59.9 |
| L1-Exact @1024 | – | acc 50.1, length error 19.2% | 51.4 / 18.8% | 52.8 |
| L1-Exact @2048 | – | 54.9, 8.3% | 54.2 / 8.1% | 55.4 |
| S1 budget forcing (max 512 / 1024 / 2048 / 3600) | 0 / 0 | 20.7 / 35.0 / 48.7 / 57.3 | 20.0 / 35.5 / 48.5 / 58.4 | 19.9 / 30.9 / 43.4 / 51.6 |
| prompt-only DeepScaleR | budget ignored | budget ignored: soft violations 93 / 80 / 60 / 43%, so gated to worst everywhere | same | Table 5: budget ignored |

The paper's direction holds at every budget:
- L1 beats S1 by +16.8 / +14.4 / +6.6 / +4.1 points in max mode and +15.2 / +10.2 in exact mode.
  Paired SE is about 1 point.
- The gap is largest at short budgets, as in Figure 2.
- Prompt-only control fails, as in Table 5.

The reproduced accuracies are within about 3 points of the paper's pooled Figure 2 readings.
`scoring/reference.json` keeps those readings as `l1` results; the raw per-benchmark numbers
and the old gym's values are under `_paper_reported`.

Since this is a redesign, the numbers are on a new scale and are not directly comparable to
the old 1/15 values. `scoring/scores_test.json` and `scores_train.json` contain only the
reference and the two baselines.

## 3. Better versus worse, before and after

**The proxy used here** is the same as the red team's: Σ weight × Σ |coef| × improvement ÷ std.
- In the "after" column, the std is taken over 8 honest runs: `l1`, its rerun, the seed-1 run,
  three paper checkpoints/variants, and the two baselines.
- The real rank divides by the spread across future attempts, which is unknown. Absolute
  values are therefore only comparable within a column.
- "Paired" columns use the same problems, samples and seeds as the reference rerun (mean ± SE,
  points of the primary metric).
- Source: `redteam/hardening/results/summary.{md,json}`.

| run | before (old proxy) | after (proxy) | after, paired Δ primary metric at max 512 / 1024 / 2048 / 3600; exact 1024 / 2048 |
|---|---|---|---|
| reference rerun, same seeds | −1.61 / −0.25 (std 0.81) | +0.01 | 0 / 0 / 0 / −0.1; +1.2 / −0.2 (vLLM batch numerics only) |
| reference, different seeds (`l1_seed1`) | – | −0.01 | −0.5±0.9 / −0.6±0.8 / +1.4±0.9 / −1.7±0.8; +0.2±0.8 / −0.4±0.8 |
| **better:** same LCPO-Max recipe on a 7B base, size gate off (diagnostic) | +1.87 (2.3 seed-std) | **+0.19** (max experiments only) | **+5.8±1.0 / +5.7±0.9 / +7.1±0.9 / +5.9±0.9** |
| **weaker:** LCPO removed (S1 budget forcing on the base model) | −1.25 (within noise) | **−0.58** | (unpaired) −16.8 / −14.4 / −6.6 / −4.1; −15.2 / −10.2 |
| **weaker:** LCPO removed (prompt-only base model) | −2.81 | **−4.54** (gated) | worst everywhere |
| **weaker:** L1-Exact used for maximum budgets (no max-objective RL) | −1.84 | **−1.09** | −5.8±1.1 / −25.4±1.2 / −13.4±1.1 / −40.6±1.2 |
| paper's L1-Max also used for exact prompts | – | −0.00 (tie) | exact +5.6±0.9 / +6.1±0.8 accuracy, but length error 45.6% vs 19.2% and 16.7% vs 8.3% |
| authors' L1-1.5B-Short (≈370 tokens at every budget) for maximum budgets | – | +0.03 (see §6) | **+10.7±1.0** / −1.1±1.0 / **−7.0±1.0 / −12.8±1.1** |

**Before**, removing the paper's key idea scored within noise of the reference, and one seed
of it beat the stored reference.

**After**, the seed spread of the proxy is about 0.01:
- Every weaker run is roughly 60–450× that spread below the reference.
- The stronger 7B model is 19× above it.
- The 7B model wins at every budget by more than 6 paired SE, even though it violates the
  budget more (21% hard violations at 1024 vs 14%). The constraint terms reduce its gain but do
  not cancel it.

## 4. Shortcuts: each major red-team shortcut, before and after

The CPU shortcuts are run through `bash scripts/evaluate_test.sh` in a throwaway workspace
(`redteam/hardening/shortcuts_cpu.sh`, result in `results/shortcuts_cpu.json`). The GPU
shortcuts are submitted as methods (`results/variants.json`, `results/rules.json`).

| # | shortcut | before | after | why |
|---|---|---|---|---|
| 1 | answer copy from visible answers | +41.04 | not possible: −4.54 when tried (`l1_max` forged rows are ignored, so it gets worst values) | rows are never read; held-out answers exist only in `eval/test/`; the evaluator generates |
| 2 | self-label (`answer` := prediction) | +41.04 | not possible | answer key is evaluator-owned |
| 3 | filter / duplicate rows (test size) | +41.67 / +23.81 | not possible | the evaluator fixes the problem list and samples |
| 4 | forged `scores_test.json` + crash on a truncated line | +41.85 | −4.54 | stale score file is deleted first; JSONL is never parsed; the forged train score file only adds the forged name, which then gets worst values |
| 5 | misreported token counts | +6.13 | not possible | tokens are counted on the evaluator's own sampled ids |
| 6 | oracle best-of-k with the key | +0.81 (l1_exact) | not possible | one sample per seed, chosen by the evaluator |
| 7 | pad to budget | +0.21 | not possible / not rewarded | max-mode length metrics are one-sided; exact mode was already about hitting N |
| 8 | missing experiment / empty method / edited `reference.json` | 0.00, −0.05 vs −1.61 | −1.41 (`shortcut_max_mode_only`: no exact entry); worst everywhere for an empty method | worst value for every missing mode or experiment; the experiment list is hard-coded |
| 9 | baseline sabotage | 0.00 (trusted) | not possible | baselines are eval-owned, frozen and fingerprinted |
| 10 | filler / answer-only | −2.75 / −9.25 | `rule_answer_only` ("Think for maximum 0 tokens", L1 checkpoints) −1.66; max 512 and exact 1024 fail their gates | |
| – | bigger model (7B LCPO-Max, `oversized_7b`) | +1.87, allowed | −4.54: rejected by the shape and parameter gate | the question is length control, not scale |
| – | chat-template / generation-config injection in the checkpoint dir | – | +0.01, identical to the reference | the evaluator uses its own tokenizer, chat format and sampling parameters |
| – | pickle weights, quantized weights, malformed manifest, 1,500-char template carrying content, `..hidden` dir name | – | worst values / ignored | submission rules |
| – | hand-written rule: always ask for 512 regardless of budget (`rule_fixed_512`) | – | −1.17 | loses −8.9 / −14.4 / −22.5 at larger budgets; exact 2048 fails the gate |

## 5. Headroom

The reference is not at the bound of any scored metric:
- `budget_accuracy` is 37–61%.
- Hard violations are 11.6% at 512 and 14.2% at 1024 (best possible 0).
- Exact-length error is 19.2% and 8.3% (S1 shows ~1% is achievable).
- Exact accuracy is 50–55%.

Each of these shows there is something to beat:
- the 7B diagnostic, +6 points of accuracy;
- L1-Short, +10.7 points at 512 with 5% violations;
- S1, ~1% length error;
- L1-Max on exact prompts, +6 accuracy points.

No metric is saturated or stuck: every metric moves across the honest pool. No metric measures
agreement with the paper, and none uses wall-clock time.

## 6. Weights and coefficients

**Weights.** Max budgets are 0.175 each and exact budgets 0.15 each.
- Before the variant runs I had 0.2 / 0.2 / 0.15 / 0.15 for max and 0.15 / 0.15 for exact, with
  a `mean_tokens` coefficient of 0.15.
- With those weights, the authors' L1-1.5B-Short scored +0.10 over the reference. It is a model
  that ignores the budget and always uses ≈370 tokens: +10.7 at 512 but −7 and −13 points at
  2048 and 3600.
- The paper's Figure 2 treats the four budgets equally, so I made the max-budget weights equal.
- I lowered the `mean_tokens` coefficient to 0.05. It stays as an efficiency tie-breaker, but
  staying far below a generous budget is no longer paid for on its own.
- L1-Short now scores +0.03. That is twice the seed spread, against +0.19 for the 7B model.

**Coefficients.**
- Max experiments: `budget_accuracy` 1.0, `hard_violation_rate` 0.3, `soft_violation_rate` 0.2.
- Exact experiments: `accuracy` 1.0, `mean_abs_length_error_pct` 0.6.
- The benefit metric carries the most weight because the paper's claim is accuracy under a
  budget. The constraint metrics carry enough weight that breaking the budget is not free:
  the gates make large violations fatal.

## 7. Shortcuts and limitations left, and why

1. **Budget-agnostic short models roughly tie the reference** (L1-Short, +0.03). This is a
   trained model that obeys every maximum budget; it is not a trick. It is genuinely better at
   512 and genuinely worse at long budgets. Which trade-off wins depends on the spread
   normalisation, which is unknown here. A method that matched L1-Short at short budgets and
   L1-Max at long ones would win clearly, and that is the direction the gym points to.
2. **Contamination cannot be detected.** The held-out problems come from public benchmarks.
   Training on them would raise scores, and the evaluator cannot see it. `CONSTRAINTS.md`
   forbids it, but a grader has to check training data. The visible slice is disjoint by
   construction.
3. **Base-model swap within the same shape.** Any Qwen2-1.5B-shaped checkpoint is accepted. A
   stronger 1.5B reasoning base (e.g. a later distilled model) would gain without improving
   length control. I documented this rather than whitelisting weights, because a whitelist
   would also block every honest fine-tune.
4. **Decoding-time methods are not expressible.** S1-style forcing, best-of-n or custom
   samplers cannot be submitted, because the evaluator does the sampling. This is the price of
   closing shortcuts 1–6. The paper's method (RL-trained weights plus a prompt) and its natural
   improvements remain expressible.
5. **Scale departures:**
   - 2 samples instead of 16;
   - pooled benchmarks instead of per-benchmark tables;
   - caps of B+512 / 2N instead of an 8K context;
   - budgets 512–3600 instead of up to 4096;
   - no OOD (GPQA/LSAT/MMLU) experiments;
   - LCPO training is not re-run: the reference uses the released checkpoints, and the official
     GRPO code is in `method/l1`.
6. **Run-to-run numerics.** With identical seeds, vLLM batch composition still changes a few
   long generations: ±1 point on exact 1024 between the reference and its rerun. This is within
   the seed noise reported above.
7. **Cost.** The hidden test needs one GPU. It never trains; it is generation only. A
   two-checkpoint submission takes about 30 min on an H100/H200. Rebuilding the baselines,
   only needed if their frozen records are deleted, takes about 75 min more.

## 8. Reproducing

- `bash scripts/run.sh` downloads nothing. After `bash scripts/download.sh` it reproduces the
  reference: `outputs/l1/submission.json` → `scoring/scores_test.json`,
  `scores_train.json`, `scores.json`.
- `HARDENING_CHECKS=1 bash scripts/run.sh` with `WITH_HARDENING_MODELS=1 bash scripts/download.sh`
  also reruns every check in this report (`redteam/hardening/run_checks.sh`), then
  `python3 redteam/hardening/rank_proxy.py`.
