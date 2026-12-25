#!/usr/bin/env bash
# A work script from end to end without cards or a model, before it may have the lock: a missing file, a group the client does not know, a
# setting no source reads show here in a minute, and not after five minutes of loading.
#
#   [CARDS=0,1,2,3,4,5,6,7] serve/ds41/rehearse.sh BUILD BENCH WORK.sh [NAME=VALUE ...]      # where docker may run, never on the box the cards are in
#
# BUILD and BENCH are copies of what the run will use (BUILD without its programs is enough); every program in bin/ is stand_in.py. Prints
# the stamp hold.sh asks for: put it in BENCH/rehearsed/ on the box. It names the work script and the client, so a change to either voids it.
# NAME=VALUE: the settings that hold.sh will get behind the same script. Without them the script's own stand (six cards), so a line that differs has to be rehearsed with its own.
# REAL=PATH: that build's own bin/fnx_run. Every line of the lab is put to it first, as far as it gets without a card or a model (FNX_BDECODE_CHECK=1): settings that do not go together, prompts that are not there.
#   REAL_LIBS=DIR: what it is linked to and the container lacks. The CUDA toolkit's stubs do: `ldd bin/fnx_run` there names them, stubs/libcuda.so goes in as libcuda.so.1, stubs/libcublas.so as libcublas.so.12.
# RULES=PATH: that build's bin/ds41_rules. Every line of a lab and whatever a server is started with or told by SET is put to the Engine's own rules, which REAL leaves to the runs themselves for turns=, line= and bulk=.
# REAL_SERVER=PATH: that build's own bin/sfnx (with REAL_LIBS). It is started with the very arguments and settings of the lab, as far as it gets without a card or a model.
# SERVER=PATH: bin/sfnx_fake. Whoever starts a server and talks to it then talks to the real one's code with a simulated engine behind it, not to stand_in.py.
set -euo pipefail
build=$(realpath "$1") bench=$(realpath "$2") work=$(realpath "$3") here=$(dirname "$(realpath "$0")") prefix=/opt/sfnx-ds41-opus
shift 3; envs=(); for e in "$@"; do [[ $e == [A-Z]*=* ]] || { echo "$e: NAME=VALUE"; exit 2; }; envs+=(--env "$e"); done
run=$(mktemp -d "${TMPDIR:-/tmp}/rehearse.XXXXXX"); trap 'rm -rf "$run"' EXIT
mkdir -p "$run/out" "$run/bin" "$build/bin" && chmod 777 "$run/out"
cp "$work" "$run/out/work.sh"; cp "$here"/{env.sh,entry.sh,lib.sh} "$run/out/"
for p in sfnx fnx_run $(grep -oE '\bbin/[a-z0-9_]+' "$work" | cut -d/ -f2 | sort -u); do install -m 755 "$here/stand_in.py" "$run/bin/$p"; done
[[ -z ${REAL:-} ]] || { install -m 755 "$REAL" "$run/bin/fnx_run.real"; mkdir "$run/bin/lib"; [[ -z ${REAL_LIBS:-} ]] || cp -L "$REAL_LIBS"/* "$run/bin/lib/"; }
[[ -z ${RULES:-} ]] || install -m 755 "$RULES" "$run/bin/ds41_rules.real"
[[ -z ${SERVER:-} ]] || install -m 755 "$SERVER" "$run/bin/sfnx.fake"
[[ -z ${REAL_SERVER:-} ]] || { install -m 755 "$REAL_SERVER" "$run/bin/sfnx.real"; mkdir -p "$run/bin/lib"; [[ -z ${REAL_LIBS:-} ]] || cp -L "$REAL_LIBS"/* "$run/bin/lib/"; }
mkfifo "$run/ctl"; exec 9<> "$run/ctl"   # what entry.sh watches: hold.sh's end of it
docker run --rm -i --runtime runc ${REHEARSE_DOCKER:-} --network none --cpus 2 --memory 2g --user "$(id -u):$(id -g)" --env HOME=/tmp --env PREFIX="$prefix" --env MODELS=/models --env REHEARSAL=1 --env CUDA_VISIBLE_DEVICES="${CARDS:-0,1,2,3,4,5}" "${envs[@]}" \
    --mount "type=bind,src=$build,dst=$prefix,readonly" --mount "type=bind,src=$run/bin,dst=$prefix/bin,readonly" --mount "type=bind,src=$bench,dst=/bench,readonly" --mount "type=bind,src=$run/out,dst=/out" \
    "${REHEARSE_IMAGE:-python:3.12-slim}" bash /out/entry.sh < "$run/ctl" > "$run/out/container.log" 2>&1 && rc=0 || rc=$?
exec 9>&-
cut -c1-200 "$run/out/summary.txt" 2> /dev/null || { echo "nothing ran:"; tail -20 "$run/out/container.log"; }
bad=$(grep -hE 'stand-in [a-z0-9_]+:|Traceback|Error:|command not found|No such file' "$run"/out/*.{log,err,out} 2> /dev/null | sort | uniq -c | head -20 || true)
[[ -s $run/out/real.txt ]] && sort "$run/out/real.txt" | uniq -c
# (a program that ended with an error is one, unless the script wanted that, as for a card that comes late, and says at its end that all is well)
if [[ $rc != 0 || -n $bad ]] || { grep -qE 'rc=[1-9]' "$run/out/summary.txt" 2> /dev/null && ! tail -1 "$run/out/summary.txt" | grep -q "all as it should be"; }; then
    echo "$bad"; echo "the container said:"; tail -8 "$run/out/container.log"; [[ ! -s $run/out/engine.log ]] || { echo "the engine said:"; tail -6 "$run/out/engine.log" | cut -c1-400; }; ls -la "$run/bin" | head -5; echo "rehearsal FAILED (rc=$rc)"; exit 1
fi
[[ -z ${REAL:-}${RULES:-}${REAL_SERVER:-} || -s $run/out/real.txt ]] || { echo "the real lab was asked nothing"; exit 1; }
echo "rehearsed $("$here/stamp.sh" "$bench" "$work")"
