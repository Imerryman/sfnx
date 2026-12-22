#!/usr/bin/env bash
# stamp.sh BENCH WORK.sh: what a rehearsal vouches for: the work script, and of the programs, helpers and settings that lie in BENCH itself those that it
# names, or that one of these names. A change to any of them voids it; a change to another client does not.
bench=$1 todo=("$2") got=()
while (( ${#todo[@]} )); do
    f=${todo[0]}; todo=("${todo[@]:1}")
    for x in "$bench"/*.py "$bench"/*.sh "$bench"/*.env "$bench"/*.json; do
        [[ -f $x && " ${got[*]} " != *" $x "* ]] || continue
        n=$(basename "$x"); [[ $n == *.py ]] && n=${n%.py}
        grep -qE "(^|[^A-Za-z0-9_])${n//./\\.}([^A-Za-z0-9_]|\$)" "$f" && { got+=("$x"); todo+=("$x"); }
    done
done
{ cat "$2"; for x in $(printf '%s\n' "${got[@]}" | LC_ALL=C sort); do basename "$x"; cat "$x"; done; } | sha256sum | cut -c1-16
