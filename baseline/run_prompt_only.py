#!/usr/bin/env python3
"""Prompt-only length-control baseline.

This uses the same generation wrapper as the method but runs an unmodified
reasoning model with a length instruction in the prompt.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "method" / "run_length_control.py")]
    cmd.extend(sys.argv[1:])
    cmd.extend(["--mode", "prompt_only"])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
