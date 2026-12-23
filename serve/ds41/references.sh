#!/usr/bin/env bash
# The CPU reference's logits on the five short texts, all of them at once, so that the file is read from disk one time:
#
#   serve/ds41/references.sh BUILD MODELS OUT [--main DIR] [--dense-q8 1]
#
# BUILD has bin/ds41_ref and ref/, MODELS the Engram tables and UD-Q4_K_XL, DIR another file's shards. OUT/NAME.lgr is what against_ref.sh reads (REF).
# No cards, but 35 threads and the whole file through RAM: not beside a run that measures time. A few minutes.
set -uo pipefail
[[ $# -ge 3 ]] || { sed -n 2,8p "$0"; exit 2; }
build=$(realpath "$1") models=$(realpath "$2"); mkdir -p "$3" && out=$(realpath "$3") || exit 2; shift 3
cd "$build" || exit 2
pids=() rc=0
for n in edits intervals rate-limiter toposort ttl-cache; do
    nice -n 5 bin/ds41_ref "$models" "ref/ds41_$n.bin" "$out/$n.lgr" --teacher "ref/ds41_${n}_maya.bin" --threads 7 "$@" > "$out/$n.log" 2>&1 &
    pids+=($!)
done
trap 'kill "${pids[@]}" 2> /dev/null' INT TERM
for p in "${pids[@]}"; do wait "$p" || rc=1; done
grep -H "matched greedy\|elapsed\|ds41_ref:" "$out"/*.log | sed 's#.*/##' | cut -c1-160
exit $rc
