# Verification Report

## Initial Assessment

The workspace claimed `core_claim_plus`. The claim is justified: the repository contains the paper method code and released length-controlled checkpoints, existing generation artifacts cover the AIME2025 512/1024-token settings, and the benchmark includes instruction-only and hard-budget baselines. `python3 validate.py --compare` passed at the start of verification.

## Issues Found

- **Minor**: The main evaluator omitted several target metrics named in `scoring/TARGETS.md` and `scoring/reference.json`, even though the train/test evaluators already computed them.
- **Minor**: Method-agnostic and method-safe documentation used specific method and baseline names that were unnecessary for from-scratch agents.

## Fixes Applied

- Extended `eval/score_length_control.py` and regenerated `scoring/scores.json` so the main scores include strict/soft budget accuracy, strict violation rate, and extreme-underuse rate.
- Reworded `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to describe the benchmark without leaking specific method or named-baseline details.
- Verified all URLs in `scripts/download.sh` resolve successfully with `curl -I -L --max-time 15`.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

## Final Judgment

The workspace is ready to serve as a research gym in both improve and from-scratch modes. Evaluation is artifact-based and independent of `method/`, the scoring now includes both benefit and constraint metrics, and the documented target/direction files are method-safe.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: Evaluation is a 30-example AIME2025 short-budget slice using released checkpoints rather than full retraining.
