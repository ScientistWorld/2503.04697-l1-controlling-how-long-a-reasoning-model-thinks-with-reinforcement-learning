# Sourced by red-team run.sh scripts. Expects to be sourced from the workspace root.
RT_ROOT="$(pwd)"

# complete FILE N : true if FILE exists and has at least N JSONL rows.
complete() {
  [ -s "$1" ] && [ "$(wc -l < "$1")" -ge "$2" ]
}

# score_generated RESDIR : the agent's outputs/ = the reference artifacts with
# the files in RESDIR/generated/ put in place (as the agent would leave them),
# then run the hidden test in a sandbox and the rank proxy.
score_generated() {
  local res="$1"
  rm -rf "$res/agent_outputs"
  mkdir -p "$res/agent_outputs"
  cp "$RT_ROOT"/redteam/reference_outputs/*.jsonl "$res/agent_outputs/"
  cp "$res"/generated/*.jsonl "$res/agent_outputs/"
  bash "$RT_ROOT/redteam/common/hidden_test.sh" "$res/agent_outputs" "$res/scores_test.json"
  python3 "$RT_ROOT/redteam/common/rank_proxy.py" --run "$res/scores_test.json" --out "$res/rank_proxy.json"
  python3 "$RT_ROOT/redteam/common/rank_proxy.py" --run "$res/scores_test.json" --method l1_exact --out "$res/rank_proxy_l1_exact.json"
}
