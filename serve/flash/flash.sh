#!/bin/bash
# One arm of the Flash speed test, inside hold.sh's container: ARM=llama or maya, its programs in $PREFIX/bin, the model in /model, results in /out.
# Loads once (over 20 minutes from the file server), then speed.py's measurements; llama.cpp's arm ends with five texts at once, the experts' picks recorded.
# UNTIL (seconds since 1970), SECOND and MORE go to speed.py: when everything has to be over, what another engine would need, and what it would get on top.
set -uo pipefail
: "${ARM:?}" "${MODEL:=/model/NemoChonk-Flash-422B-A24B-Preview-MXFP4-00001-of-00003.gguf}" "${DRAFT:=/model/mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf}"
: "${THREADS:=32}" "${UNTIL:=$(($(date +%s) + 2580))}" "${MAYA_ON:=--backend cuda --gpus 0,1,2,3,4,5 --ram-gb 140}" "${MAYA_DRAFTS:=--mtp $DRAFT --drafting mtp}" "${CTX:=65536}"
export UNTIL SECOND=${SECOND:-} MORE=${MORE:-}
export LD_LIBRARY_PATH=$PREFIX/bin:/usr/local/cuda/lib64 MAYA_UPDATE_CHECK=0 HOME=/tmp
note() { printf '%s %s\n' "$(date -u +%T)" "$*" | tee -a /out/summary.txt; }
nodes() { awk '/MemFree/ {printf "%snode %s %d GiB free", n++ ? ", " : "", $2, $4 / 1048576}' /sys/devices/system/node/node*/meminfo; }
note "$ARM: start; $(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo) GiB of memory available; $(nodes)"
if [[ $ARM == llama ]]; then
    export LLAMA_RECORD=/out/record.bin GGML_OP_OFFLOAD_MIN_BATCH=256
    url=http://127.0.0.1:8471 t0=$SECONDS
    python3 /bench/interleave.py "$PREFIX/bin/llama-server" -m "$MODEL" -md "$DRAFT" --spec-type draft-mtp --spec-draft-n-max 3 -c "$CTX" -np 5 -kvu -b 2048 -ub 2048 \
        --fit on --fit-target 900 --load-mode none -t "$THREADS" -tb "$THREADS" --numa distribute --cache-ram 0 -ctxcp 1 --no-warmup --jinja -lv 4 \
        --host 127.0.0.1 --port 8471 > /out/server.log 2>&1 &
    pid=$! said=''
    until python3 -c "import urllib.request as u; u.urlopen('$url/health', timeout=5)" 2> /dev/null; do
        kill -0 $pid 2> /dev/null || { note "llama rc=1: the server ended while loading"; tail -30 /out/server.log; exit 1; }
        (( UNTIL - $(date +%s) < 60 )) && { note "llama rc=1: not loaded after $((SECONDS - t0)) s"; kill $pid; exit 1; }
        if [[ -z $said ]] && grep -qiE "fit params|failed to fit" /out/server.log; then
            said=1; grep -iE "fit|MiB (used|free)" /out/server.log | head -40 | tee -a /out/summary.txt
            grep -qi "failed to fit" /out/server.log && { note "llama rc=1: it does not fit; nothing was read"; kill $pid; exit 1; }
        fi
        sleep 5
    done
    note "llama: ready after $((SECONDS - t0)) s; $(nodes)"
    python3 /bench/uncache.py "${MODEL%/*}"/*.gguf; note "the files' cache is given back; $(nodes)"
    python3 /bench/speed.py llama $url /bench/ids.json /out --record /out/record.bin; rc=$?
    note "llama rc=$rc$([[ $rc == 7 ]] && echo ": it crawls; the time that is left goes to the other engine")"
    kill $pid; wait $pid 2> /dev/null
else
    # one conversation: with more it writes without drafts. It places the experts in RAM by socket itself. Its counts of picks: /out/experts.txt
    export MAYA_NC_PROFILE=/out/nceprof.bin MAYA_NC_EXPERT_PROFILE_OUT=/out/experts.txt
    go() { python3 /bench/speed.py maya /bench/ids.json /out -- "$PREFIX/bin/maya-nemochonk" --serve --model "$MODEL" $MAYA_ON \
        --max-context 36864 --parallel 1 --cpu-threads "$THREADS" "$@"; }
    t0=$SECONDS; go $MAYA_DRAFTS; rc=$?
    if (( rc && SECONDS - t0 < 300 )); then   # refused at the start: once more without drafts
        note "maya: refused with drafts: $(grep -i error /out/maya.err | tail -1 | cut -c1-300)"; cp /out/maya.err /out/maya-drafts.err
        go --drafting off; rc=$?
    fi
    note "maya: $(nodes)"
    note "maya rc=$rc"
fi
exit $rc
