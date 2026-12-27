#!/usr/bin/env bash
# polyglot_side.sh OUT CONTAINER: what hold.sh runs beside a served engine (SIDE=, on the box itself) for Aider's Polyglot benchmark: the aider-polyglot
# image in the engine's container's network, loopback and nothing else, on the one core the engine's CPU pool leaves free, with WORKERS exercises at
# a time (4). It takes no new exercise once somebody waits for the cards (OUT/yield) or MINUTES are over, lets those under way end (15 minutes at
# most: what is cut off starts over next time), and then writes OUT/side.done, which the served step waits for, with the worker exit code in side.rc. GO=1: it begins when OUT/go is there.
# An engine that dies is started again by the front end's next request, and aider asks again: a line in POLYGLOT/crashes.log each time (crash_note.py),
# and after RESTARTS of them (3) the run ends. POLY_DIR: its folder (order.txt, model-settings.yml, polyglot_worker.py,
# the caches of polyglot_caches.sh, the results). POLY_RUNS="NAME:EFFORT:MOST ...": one after the other on this load (ds41:high:); MOST: only the first so many. NAME:EFFORT::OTHER goes
# on from what the run OTHER got wrong, for a third and fourth try, with OTHER.replies.jsonl; NAME:EFFORT::OTHER+thoughts sends the thinking of the earlier replies along. POLY_COMMIT: BUILD's, for the
# settings file; everything else that is written down beside a run: poly_record.py.
set -uo pipefail
here=$(dirname "$(realpath "$0")") out=$1 cname=$2
worker=$cname-polyglot
export POLY_CONTAINER="$worker"
watch=''
trap 'exit 143' TERM INT HUP
trap 'rc=$?; docker kill "$worker" > /dev/null 2>&1; [[ -n $watch ]] && kill $watch 2> /dev/null; echo "$rc" > "$out/side.rc"; touch "$out/side.done"' EXIT
P=${POLY_DIR:?set POLY_DIR to the benchmark work directory}
if [[ ! -r $P/order.txt || ! -r $P/model-settings.yml ]]; then
    echo "POLY_DIR must contain order.txt and model-settings.yml" >&2
    exit 2
fi
# what goes on, written down from the outside (poly_record.py; a route log, if there is one, kept small): both end by themselves after the run, and a second client on the same load finds them there
if [[ ! -e $out/rec ]]; then
    setsid nice -n 5 taskset -c "${POLY_CPUS:-35,71}" python3 "$here/poly_record.py" host "$out" "$cname" > "$out/record.log" 2>&1 < /dev/null &
    ( until [[ -e $out/routes.txt || -e $out/rc ]]; do sleep 5; done; [[ -e $out/routes.txt ]] && exec setsid taskset -c "${POLY_CPUS:-35,71}" bash "$here/squeeze_log.sh" "$out/routes.txt" ) > "$out/squeeze.log" 2>&1 < /dev/null &
fi
until compgen -G "$out/*.ready" > /dev/null && [[ -z ${GO:-} || -e $out/go ]]; do sleep 2; (( SECONDS < 60 )) || docker inspect "$cname" > /dev/null 2>&1 || exit 1; done
[[ -e $out/rec/settings.json ]] && mv "$out/rec/settings.json" "$out/rec/settings.$(date -u +%H%M%S).json"   # (the client before this one)
python3 "$here/poly_record.py" settings "$out" "$P" || true
end=$((SECONDS + 60 * ${MINUTES:-60})); rm -f "$P/stop"
( crashes=0 i=0
  while [[ ! -e $P/stop ]]; do
    sleep 3
    # an engine stuck in a CUDA call: nobody else would end it. DeepSeek's front end starts a new one at the next request; Qwen's ends with it, and the queue's next line goes on
    if (( ++i % 10 == 0 )) && python3 "$here/hang.py" "$out" >> "$P/crashes.log"; then docker exec "$cname" pkill -9 -f bin/sfnx; sleep 60; fi
    n=$(cat "$out"/*.server.log 2> /dev/null | grep -c "the engine had stopped")
    if (( n > crashes )); then
        crashes=$n; label=$(basename "$(ls "$out"/*.server.log | head -1)" .server.log)
        python3 "$here/crash_note.py" "$out" "$label" "$n" | tee -a "$P/crashes.log"
        (( n > ${RESTARTS:-3} )) && { echo "$(date -u +%T) $n restarts: enough" | tee -a "$P/crashes.log"; touch "$P/stop"; docker kill "$worker" > /dev/null 2>&1; break; }
    fi
    [[ -e $out/yield ]] || (( SECONDS > end )) || continue
    touch "$P/stop"; echo "$(date -u +%T) no new exercise"
  done
  last=$((SECONDS + 900)); while (( SECONDS < last )) && docker inspect "$cname" > /dev/null 2>&1; do sleep 5; done; docker kill "$worker" > /dev/null 2>&1 ) & watch=$!   # nobody to answer it any more, or long enough
status=0
for spec in ${POLY_RUNS:-ds41:high:}; do
[[ -e $P/stop ]] && break
IFS=: read -r run effort most on <<< "$spec"; keep=''; [[ $on == *+thoughts ]] && { keep=1 on=${on%+thoughts}; }
docker run --rm --pull=never --name "$worker" --network "container:$cname" --cpuset-cpus "${POLY_CPUS:-35,71}" --memory 6g --memory-swap 6g --pids-limit 2048 --cgroup-parent=tests.slice \
    --security-opt no-new-privileges --cap-drop ALL --cap-add CHOWN --cap-add DAC_OVERRIDE -u "$(id -u):$(id -g)" -v "$P:/work" -v "$here/polyglot_worker.py:/work/polyglot_worker.py:ro" -w /aider \
    -e AIDER_DOCKER=1 -e AIDER_BENCHMARK_DIR=/work -e OPENAI_API_BASE=http://127.0.0.1:8097/v1 -e OPENAI_BASE_URL=http://127.0.0.1:8097/v1 -e OPENAI_API_KEY=none -e HOME=/work \
    -e PYTHONPATH= -e EFFORT="${effort:-high}" -e GO_ON="$on" -e KEEP="$keep" -e BUILD="$(basename "$(sed -n 2p "$out/args.txt")")" -e CARGO_HOME=/work/cargo -e GRADLE_USER_HOME=/work/gradle-home -e CARGO_NET_OFFLINE=true -e AIDER_ANALYTICS=false -e LITELLM_LOCAL_MODEL_COST_MAP=True "${POLY_IMAGE:-aider-polyglot:5dc9490}" \
    python3 /work/polyglot_worker.py "$run" "${POLY_MODEL:-openai/deepseek-v4.1-flash-1214-ud-q4_k_xl}" "${WORKERS:-4}" ${most:-} >> "$P/$run.log" 2>&1 &
client=$!
wait "$client"; rc=$?; (( rc == 0 )) || status=$rc; echo "$(date -u +%T) $run at ${effort:-high}: worker rc=$rc; $(cat "$P/$run.left" 2> /dev/null) exercises left"
done
touch "$P/stop"
exit "$status"
