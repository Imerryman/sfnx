#!/bin/bash
# rehearse.sh slot: slot.sh's order and its stop, with a stand-in for hold.sh.
# rehearse.sh speed|quality BIN_DIR OUT: the same scripts as on the GPU host, with llama.cpp on this machine's CPU and a small random model of Flash's exact
# layout (stand_in.py). In a throwaway container only: it makes /model, /bench and /out. IDS: the speed test's prompts as token ids; GGUF_PY: llama.cpp's
# gguf-py. The answers are nonsense and nothing is offered or kept as with the real model; what is proven is that every step runs and is read back right.
set -uo pipefail
what=$1 bin=${2:-} out=${3:-} here=$(dirname "$(realpath "$0")") root=$(realpath "$(dirname "$(realpath "$0")")/../..")
if [[ $what == slot ]]; then
    try() {   # NAME, what the stand-in does with llama.cpp's arm, whom to stop, what has to have run
        local B=/tmp/slot-$1 t0=$SECONDS; rm -rf "$B"; mkdir -p "$B/serve" "$B/runs"; touch "$B/lock"
        cat > "$B/serve/hold.sh" <<'STUB'
#!/usr/bin/env bash
flock -n "$LOCK" true && { echo "hold: run me under flock"; exit 2; }
d=runs/$(date -u +%H%M%S%N)-$1; mkdir -p "$d"; echo "$1 ${CARDS:-default}" >> ran; echo $$ > pid; stop=''; trap 'stop=1' TERM
[[ $1 == maya || $DOES == ends ]] && exit 0
[[ $DOES == nofit ]] && { echo "failed to fit params to free device memory" > "$d/server.log"; exit 3; }
[[ $DOES == breaks ]] && { echo "some other error" > "$d/server.log"; exit 3; }
echo "failed to fit" > "$d/server.log"; for i in $(seq 60); do [[ -n $stop ]] && break; sleep 0.5 & wait $!; done
sleep 1; echo "stopping: signal" > "$d/hold.log"; exit 143
STUB
        chmod +x "$B/serve/hold.sh"
        DOES=$2 BASE=$B LOCK=$B/lock LLAMA_CARDS=x,y bash "$here/slot.sh" > "$B/log" 2>&1 & local p=$!
        if [[ $3 != nobody ]]; then sleep 2; if [[ $3 == slot ]]; then kill -TERM $p; else kill -TERM "$(cat "$B/pid")"; fi; fi
        wait $p; local rc=$? free=held; flock -n "$B/lock" true && free=free
        [[ $(tr '\n' ';' < "$B/ran") == "$4" && $free == free ]] && echo "OK    slot, $1: ran $4 exit $rc, $((SECONDS - t0)) s, lock free" || { echo "FAIL  slot, $1: ran $(tr '\n' ';' < "$B/ran") exit $rc, lock $free"; cat "$B/log"; }
    }
    try fits ends nobody "llama x,y;"; try "does-not-fit" nofit nobody "llama x,y;maya default;"; try "other-error" breaks nobody "llama x,y;"
    try "stop-the-slot" waits slot "llama x,y;"; try "stop-the-hold" waits hold "llama x,y;"
    exit
fi
: "${IDS:?}" "${GGUF_PY:?}"
[[ -s /tmp/model/stand-in.gguf ]] || python3 "$here/stand_in.py" "$GGUF_PY" "$root/data/flash-layout/gguf_chat_template.jinja" /tmp/model || exit 1
rm -rf /tmp/bench "$out"; mkdir -p "$out" /tmp/prefix /tmp/bench; cp "$here"/*.py "$here"/*.sh /tmp/bench/; cp "$IDS" /tmp/bench/ids.json
sed -i "s/^SHORT, ANSWER, LONG = 300, 100, 2500/SHORT, ANSWER, LONG = 120, 40, 200/" /tmp/bench/speed.py; grep "^SHORT, ANSWER" /tmp/bench/speed.py
ln -sfn /tmp/model /model; ln -sfn /tmp/bench /bench; ln -sfn "$out" /out; ln -sfn "$bin" /tmp/prefix/bin
export MODEL=/model/stand-in.gguf DRAFT=/model/mtp-stand-in.gguf THREADS=${THREADS:-5} LOAD_S=300 PREFIX=/tmp/prefix
if [[ $what == speed ]]; then
    ARM=llama bash "$here/flash.sh"; echo "== exit $?"
    python3 /bench/picks.py "$out/record.bin" "$out/results.jsonl" /bench/ids.json --rows "$out/rows.json"
    python3 - "$out" <<'PY'
import json, sys
for x in map(json.loads, open(sys.argv[1] + '/results.jsonl')): print('by the server:', x['part'], x['name'], 'offered', x.get('offered'), 'kept', x.get('kept'), 'wrote', x.get('wrote'), x.get('error') or '')
PY
    exit
fi
# the trial: in place of the bench's script and Aider's image, three chats as aider sends them, then 60 results of which 42 are right: the rule has to end it
mkdir -p /tmp/poly /tmp/serve; rm -f /tmp/poly/*; for i in $(seq 225); do echo "python/exercise-$i"; done > /tmp/poly/order.txt
cat > /tmp/serve/polyglot_side.sh <<'STUB'
out=$1
until compgen -G "$out/*.ready" > /dev/null && [[ -e $out/go ]]; do sleep 1; done
rm -f "$POLYGLOT/stop"
python3 - <<'PY'
import json, os, threading, urllib.request
def chat(i):
    body = dict(model=os.environ["POLY_MODEL"].split("/", 1)[1], messages=[dict(role="system", content="Act as an expert software developer."), dict(role="user", content=f"Write exercise {i}.")], max_tokens=30, stream=False)
    r = urllib.request.Request("http://127.0.0.1:8097/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer none"})
    a = json.loads(urllib.request.urlopen(r, timeout=300).read()); print("chat", i, a["model"], a["usage"], a["choices"][0]["finish_reason"], sorted(a["choices"][0]["message"]))
ts = [threading.Thread(target=chat, args=(i,)) for i in range(3)]
for t in ts: t.start()
for t in ts: t.join()
P = os.environ["POLYGLOT"]
with open(P + "/" + os.environ["POLY_RUN"] + ".done.jsonl", "w") as f:
    for i in range(60): f.write(json.dumps(dict(ex=f"python/exercise-{i + 1}", outcomes=[i % 2 == 0, i < 42] if i < 42 else [False, False])) + "\n")
PY
for _ in $(seq 40); do [[ -e $POLYGLOT/stop ]] && break; sleep 1; done
[[ -e $POLYGLOT/stop ]] && echo "stopped by the rule" || echo "NOT STOPPED"
touch "$out/side.done"
STUB
export LANES=3 CTX=24576 PICKS_MIN=1 HOURS=1
BENCH_SERVE=/tmp/serve POLYGLOT=/tmp/poly bash "$here/quality_side.sh" "$out" none > "$out/side.log" 2>&1 & side=$!
bash "$here/quality.sh"; echo "== exit $?"; wait $side
cat "$out/side.log" "$out/gate.log"; ls -la "$out"
