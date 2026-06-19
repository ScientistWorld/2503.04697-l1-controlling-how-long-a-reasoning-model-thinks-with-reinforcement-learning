# Progress

## What Works

- The paper has been analyzed and the benchmark is organized around the central claim: controlling reasoning length while preserving math accuracy.
- The official L1 repository is present under `method/l1`, including LCPO/GRPO training code and the paper's length reward functions.
- A reusable inference path in `method/run_length_control.py` runs local Hugging Face checkpoints without internet and writes artifact JSONL files for evaluation.
- A prompt-only baseline wrapper is available in `baseline/run_prompt_only.py`.
- AIME2025 evaluation data has been prepared in `data/aime2025_eval.jsonl`.
- The evaluator in `eval/score_length_control.py` reads method artifacts only and writes `scoring/scores.json`.
- `python validate.py --reference-only` passes.
- Continuation audit on 2026-06-18 found no existing `scoring/scores.json` or job outputs, so the milestone remains `none` pending a compute run.

## Results

- No reproduced scores have been produced yet. The first submitted job will evaluate released L1-Max and the prompt-only DeepScaleR baseline on a small AIME2025 slice at 512 and 1024 token budgets.

## Remaining

- Run the smoke job and inspect `scoring/scores.json`.
- If the method executes successfully, update the milestone to `method_runs`.
- If L1-Max shows better length adherence than prompt-only generation while retaining non-trivial accuracy, expand the run to more AIME2025 examples and claim `core_claim`.
- Add L1-Exact and additional budgets after the minimum claim is established.

## Issues

- Shared model storage was not writable in this environment, so required checkpoints were downloaded into `data/downloads/`, which is gitignored and repopulated by `scripts/download.sh`.
- The first run uses released L1-Max weights rather than retraining LCPO from scratch. The official training implementation is included for auditability and future expansion.
- Fixed a reproducibility issue in `scripts/download.sh`: the script now invokes the Hugging Face CLI through `uv tool run` instead of assuming an `hf` executable is already installed, and the size estimate now reflects both checkpoints.
- Job `81c883bb-4e5` failed before running the method because the container provides `python3` but not `python`. All shell scripts now invoke `python3` explicitly.
- Job `0dafe219-8a0` loaded the DeepScaleR checkpoint but failed at generation because `run_length_control.py` passed a tokenizer `BatchEncoding` as the positional input to `model.generate`. The wrapper now passes `input_ids` and `attention_mask` explicitly.
- The next smoke retry uses 2 AIME2025 examples and a 1536-token generation cap to keep the test-node run bounded while still allowing length violations to appear.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- The first smoke job evaluates 4 AIME2025 examples instead of the paper's full benchmark. This is a scale reduction for container and pipeline validation only.
- The benchmark initially uses the paper authors' released L1-Max checkpoint rather than running the full 700-step/120-step LCPO training sequence. The LCPO reward and GRPO training code from the official implementation is included in `method/l1`; full retraining remains future work after the evaluation pipeline is proven.
