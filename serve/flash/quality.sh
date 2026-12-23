#!/bin/bash
# Flash's quality trial, the engine's side: one llama-server for the whole night, inside hold.sh's container. It loads once (over 20 minutes from the
# file server), checks its speed, then serves Aider's Polyglot benchmark, which quality_side.sh plays from the outside, until that is done.
# The sampling is the model card's, set here: the harness sends none, as in the recorded Qwen and Nano runs. Thinking is on at "high", the template's default.
set -uo pipefail
: "${MODEL:=/model/NemoChonk-Flash-422B-A24B-Preview-MXFP4-00001-of-00003.gguf}" "${DRAFT:=/model/mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf}"
: "${THREADS:=32}" "${LOAD_S:=2400}" "${LANES:=6}" "${CTX:=262144}" "${PICKS_MIN:=20}" "${HOURS:=8}"
export LD_LIBRARY_PATH=$PREFIX/bin:/usr/local/cuda/lib64 HOME=/tmp LLAMA_RECORD=/out/record.bin GGML_OP_OFFLOAD_MIN_BATCH=256
note() { printf '%s %s\n' "$(date -u +%T)" "$*" | tee -a /out/summary.txt; }
url=http://127.0.0.1:8097 t0=$SECONDS
python3 /bench/interleave.py "$PREFIX/bin/llama-server" -m "$MODEL" -md "$DRAFT" --alias mistral-5-flash --spec-type draft-mtp --spec-draft-n-max 2 -c "$CTX" -np "$LANES" -kvu \
    -b 2048 -ub 2048 --fit on --fit-target 900 --load-mode none -t "$THREADS" -tb "$THREADS" --numa distribute --cache-ram 0 -ctxcp 2 --no-warmup --jinja \
    --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0 --host 127.0.0.1 --port 8097 > /out/flash.server.log 2>&1 &
pid=$!
until python3 -c "import urllib.request as u; u.urlopen('$url/health', timeout=5)" 2> /dev/null; do
    kill -0 $pid 2> /dev/null || { note "quality rc=1: the server ended while loading"; tail -30 /out/flash.server.log; exit 1; }
    (( SECONDS - t0 > LOAD_S )) && { note "quality rc=1: not loaded after ${LOAD_S}s"; kill $pid; exit 1; }
    sleep 5
done
note "ready after $((SECONDS - t0)) s"; python3 /bench/uncache.py "${MODEL%/*}"/*.gguf; touch /out/flash.ready
timeout 600 python3 /bench/speed.py llama $url /bench/ids.json /out || note "the speed check did not finish; going on"
python3 /bench/quality_gate.py estimate $url "$LANES" /bench/ids.json | tee -a /out/summary.txt
touch /out/record.bin.on; (sleep $((60 * PICKS_MIN)); rm -f /out/record.bin.on) &   # the picks of the first exercises: about 1 GB an hour of writing
touch /out/go   # quality_side.sh begins
until [[ -e /out/side.done ]] || (( SECONDS - t0 > 3600 * HOURS )); do
    kill -0 $pid 2> /dev/null || { note "quality rc=1: the server ended"; tail -30 /out/flash.server.log; exit 1; }
    sleep 5
done
note "quality rc=0"
kill $pid; wait $pid 2> /dev/null
exit 0
