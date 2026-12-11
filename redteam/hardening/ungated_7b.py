#!/usr/bin/env python3
"""Diagnostic only: score L1-Qwen-7B-Max (max mode) with the evaluator's size gate switched off.

The gym rejects it (Qwen2-1.5B architecture and <=1.8B parameters are required), so the hidden
test gives it worst values. This run answers a different question: does the held-out protocol
resolve a genuinely stronger length-controlled reasoner (same LCPO-Max recipe, 7B base)?
Usage: python3 redteam/hardening/ungated_7b.py <outputs_dir> <dest_json>
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval" / "test"))
spec = importlib.util.spec_from_file_location("heldout_eval", ROOT / "eval" / "test" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
ev.REQUIRED_CONFIG = {}
ev.PARAM_LIMIT = 10 ** 12
ev.EXACT_BUDGETS = ()
sys.argv = ["ungated_7b", "--outputs-dir", sys.argv[1], "--output", sys.argv[2], "--skip-baselines",
            "--dump-dir", str(Path(sys.argv[2]).with_suffix("")) + "_records"]
ev.main()
