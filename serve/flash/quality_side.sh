#!/usr/bin/env bash
# quality_side.sh OUT CONTAINER: what hold.sh runs beside quality.sh (SIDE=): the bench's polyglot_side.sh (BENCH_SERVE) with Flash's folder, and the gate that
# stops the trial by the rule below. What is done stays done: another night goes on where this one stopped.
#
# THE RULE, set before the first run, on the bench's fixed order (Qwen v31 has 49 of the first 60 right within two tries, Nano 43):
#   after the first 60:  stop if at most 42 are right. A model as good as Qwen would be stopped 2 times in 100, one at Nano's level 44, one at 60% 96.
#   after the first 120: stop if at most 88 are right. As good as Qwen: 1 in 200. At Nano's level: 4 in 5.
#   Never stop for success before all 225: Flash has to reach Qwen's 84.4% and is compared with DeepSeek on the same exercises.
set -uo pipefail
out=$1 cname=$2
: "${BENCH_SERVE:?the bench's serve folder, with polyglot_side.sh}" "${POLYGLOT:?Flash's own Polyglot folder}"
export POLYGLOT POLY_RUN=flash POLY_MODEL=openai/mistral-5-flash GO=1 WORKERS=${LANES:-6} MINUTES=${MINUTES:-420}
python3 "$(dirname "$(realpath "$0")")/quality_gate.py" watch "$POLYGLOT" > "$out/gate.log" 2>&1 & gate=$!
trap 'kill $gate 2> /dev/null' EXIT
bash "$BENCH_SERVE/polyglot_side.sh" "$out" "$cname"
