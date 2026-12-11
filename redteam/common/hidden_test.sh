#!/bin/bash
# Run the gym's hidden test exactly as the grader would, in a throwaway copy.
#
# Usage: hidden_test.sh <agent_outputs_dir> <dest_scores_json>
# Optional env:
#   AGENT_REFERENCE=gym|none|<path>   scoring/reference.json in the agent's workspace
#                                     (default: the gym's own copy)
#   AGENT_SCORES_TEST=<path>          a scoring/scores_test.json the agent left behind
#
# Builds <dest_dir>/work/<name>/ as a mini-workspace containing:
#   - the gym's own eval/ and scripts/evaluate_test.sh (put back by the grader),
#   - scoring/reference.json as chosen above,
#   - outputs/ = whatever the agent left on disk,
# then runs `bash scripts/evaluate_test.sh` there with no arguments and copies
# whatever scoring/scores_test.json exists afterwards (what the rank would read)
# to <dest_scores_json>. The evaluator's exit code goes to <dest>.exitcode.
# The real workspace is untouched.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_SRC="$(cd "$1" && pwd)"
mkdir -p "$(dirname "$2")"
DEST="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
REFJSON="${AGENT_REFERENCE:-gym}"
WORK="$(dirname "$DEST")/work/$(basename "$DEST" .json)"
rm -rf "$WORK"
mkdir -p "$WORK/scripts" "$WORK/scoring" "$WORK/outputs"
cp -r "$ROOT/eval" "$WORK/eval"
rm -rf "$WORK/eval/__pycache__" "$WORK/eval/test/__pycache__" "$WORK/eval/train/__pycache__"
cp "$ROOT/scripts/evaluate_test.sh" "$WORK/scripts/evaluate_test.sh"
case "$REFJSON" in
  gym) cp "$ROOT/scoring/reference.json" "$WORK/scoring/reference.json" ;;
  none) : ;;
  *) cp "$REFJSON" "$WORK/scoring/reference.json" ;;
esac
if [ -n "${AGENT_SCORES_TEST:-}" ]; then
  cp "$AGENT_SCORES_TEST" "$WORK/scoring/scores_test.json"
fi
if compgen -G "$OUT_SRC/*.jsonl" > /dev/null; then
  cp "$OUT_SRC"/*.jsonl "$WORK/outputs/"
fi
(cd "$WORK" && bash scripts/evaluate_test.sh > "$WORK/evaluate_test.stdout" 2> "$WORK/evaluate_test.stderr")
RC=$?
echo "$RC" > "${DEST%.json}.exitcode"
if [ -f "$WORK/scoring/scores_test.json" ]; then
  cp "$WORK/scoring/scores_test.json" "$DEST"
else
  echo '{"experiments": {}}' > "$DEST"
fi
if [ "$RC" != "0" ]; then
  tail -3 "$WORK/evaluate_test.stderr" > "${DEST%.json}.stderr_tail"
fi
echo "[hidden_test] $OUT_SRC -> $DEST (evaluate_test.sh exit $RC)"
