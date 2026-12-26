#!/usr/bin/env bash
# A work script from end to end without cards or a model, before it may have the lock: a missing file, a group the client does not know, a
# setting no source reads show here in a minute, and not after five minutes of loading.
#
#   serve/ds41/rehearse.sh BUILD BENCH WORK.sh      # where docker may run, never on the box the cards are in
#
# BUILD and BENCH are copies of what the run will use (BUILD without its programs is enough); every program in bin/ is stand_in.py. Prints
# the stamp hold.sh asks for: put it in BENCH/rehearsed/ on the box. It names the work script and the client, so a change to either voids it.
set -euo pipefail
build=$(realpath "$1") bench=$(realpath "$2") work=$(realpath "$3") here=$(dirname "$(realpath "$0")") prefix=${PREFIX:-/opt/sfnx-ds41-opus}
run=$(mktemp -d "${TMPDIR:-/tmp}/rehearse.XXXXXX"); trap 'rm -rf "$run"' EXIT
mkdir -p "$run/out" "$run/bin" "$build/bin" && chmod 777 "$run/out"
cp "$work" "$run/out/work.sh"; cp "$here"/{env.sh,entry.sh,lib.sh} "$run/out/"
for p in sfnx fnx_run $(grep -oE '\bbin/[a-z0-9_]+' "$work" | cut -d/ -f2 | sort -u); do install -m 755 "$here/stand_in.py" "$run/bin/$p"; done
mkfifo "$run/ctl"; exec 9<> "$run/ctl"   # what entry.sh watches: hold.sh's end of it
docker run --rm -i --runtime runc ${REHEARSE_DOCKER:-} --network none --cpus 2 --memory 2g --user "$(id -u):$(id -g)" --env HOME=/tmp --env PREFIX="$prefix" --env MODELS=/models --env REHEARSAL=1 --env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
    --mount "type=bind,src=$build,dst=$prefix,readonly" --mount "type=bind,src=$run/bin,dst=$prefix/bin,readonly" --mount "type=bind,src=$bench,dst=/bench,readonly" --mount "type=bind,src=$run/out,dst=/out" \
    "${REHEARSE_IMAGE:-python:3.12.3-slim}" bash /out/entry.sh < "$run/ctl" > "$run/out/container.log" 2>&1 && rc=0 || rc=$?
exec 9>&-
cut -c1-200 "$run/out/summary.txt" 2> /dev/null || { echo "nothing ran:"; tail -20 "$run/out/container.log"; }
bad=$(grep -hE 'stand-in [a-z0-9_]+:|Traceback|Error:|command not found|No such file' "$run"/out/*.{log,err,out} 2> /dev/null | sort | uniq -c | head -20 || true)
if [[ $rc != 0 || -n $bad ]] || grep -qE 'rc=[1-9]' "$run/out/summary.txt" 2> /dev/null; then
    echo "$bad"; echo "the container said:"; tail -8 "$run/out/container.log"; ls "$run/bin" | tr '\n' ' '; tail -n 12 "$run"/out/*.server.log 2> /dev/null | cut -c1-300; echo "rehearsal FAILED (rc=$rc)"; exit 1
fi
echo "rehearsed $("$here/stamp.sh" "$bench" "$work")"
