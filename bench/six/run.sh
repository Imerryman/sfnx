#!/usr/bin/env bash
# One GPU run of the box's V100s: a container of its own around bench.py, under the box's test lock, ended by whichever
# comes first of the bench's end, the time limit, a hot card, unreadable sensors, short memory or disk, or the caller's
# session closing. Nothing here starts or stops anything it did not start.
#
#   ssh gpuhost bash six/run.sh NAME MINUTES TREE [bench.py arguments] < <(sleep 9000)
#
# NAME: the run's folder under runs/ (the time is put before it); MINUTES: the hard limit, load and teardown included (at
# most 45); TREE: a folder of trees/ (bin/sfnx, bin/sfnx_stage_f2, data/, ref/, front/). stdin held open is the caller's
# sign of life: its end stops the run (NOWATCH=1: no caller to watch).
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) base=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
name=${1:?NAME} minutes=${2:?MINUTES} tree=${3:?TREE}
shift 3
[[ "$name" =~ ^[a-z0-9._-]{1,48}$ && "$minutes" =~ ^[0-9]{1,2}$ && "$minutes" -ge 1 && "$minutes" -le 45 ]] || { echo "bad NAME or MINUTES" >&2; exit 2; }
[[ -x "$base/trees/$tree/bin/sfnx" ]] || { echo "no $base/trees/$tree/bin/sfnx" >&2; exit 2; }

# this box: its cards in PCI order (the first stage's four, then the last's), image, models, python and lock (host.env.example)
source "$here/host.env" || exit 2
(( ${#cards[@]} >= 6 )) && [[ -n "$image" && -e "$model" && -d "$draft" && -d "$venv" && -n "$lock" ]] || { echo "host.env: incomplete" >&2; exit 2; }
hot=81 min_avail_mib=$((10 * 1024)) min_disk_kib=$((16 * 1024 * 1024))
mem=${MEM_GIB:-120}

say() { echo "$(date -u +%H:%M:%S) run.sh: $*"; }
smi() { timeout 3 nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits -i "$(IFS=,; echo "${cards[*]}")"; }
idle() {
    local m
    m=$(smi memory.used) || return 1
    [[ $(wc -l <<< "$m") == "${#cards[@]}" ]] && ! grep -qv '^0$' <<< "$m"
}

exec 9> "$lock"
say "waiting for the test lock (up to ${LOCK_WAIT:-7200} s)"
flock -w "${LOCK_WAIT:-7200}" 9 || { say "the lock stayed taken"; exit 75; }
start=$SECONDS
limit=$((minutes * 60))
out=$base/runs/$(date -u +%Y%m%dT%H%M%SZ)-$name
mkdir -p "$out" || exit 2
box=sfnx-six-$(basename "$out" | tr '[:upper:]' '[:lower:]')
say "lock held; $out"
cid=""
finish() {
    trap - EXIT INT TERM HUP
    if [[ -n "$cid" ]]; then
        docker stop -t 20 "$cid" > /dev/null 2>&1
        docker rm -f "$cid" > /dev/null 2>&1
        docker ps -a --no-trunc --format '{{.ID}}' | grep -qx "$cid" && say "OUR CONTAINER IS STILL THERE: $cid"
    fi
    for _ in $(seq 60); do idle && break; sleep 1; done
    if idle; then say "the cards are at 0 MiB"; else say "CARDS NOT IDLE: $(smi index,memory.used | tr '\n' ' ')"; fi
    say "${why:-ended}; held the lock $((SECONDS - start)) s"
    echo "${why:-ended}" > "$out/end.txt"
}
trap finish EXIT
trap 'why="signal"; exit 130' INT TERM HUP

idle || { why="cards not idle at the start: $(smi index,memory.used | tr '\n' ' ')"; exit 1; }
avail=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
(( avail - mem * 1024 >= min_avail_mib )) || { why="$avail MiB available: a cap of $mem GiB would leave under 10 GiB"; exit 1; }
(( $(df --output=avail / | tail -1) > min_disk_kib )) || { why="under 16 GB free on /"; exit 1; }

dev=()
[[ "$draft" == "$models"/* ]] || dev+=(-v "$draft:$draft:ro")
for u in "${cards[@]}"; do dev+=(--device "nvidia.com/gpu=$u"); done
[[ -n "${nsys:-}" ]] && dev+=(-v "$nsys:$nsys:ro" -e SIX_NSYS="$nsys")   # a layout with "prof"
[[ -n "${replay:-}" ]] && dev+=(-v "$replay:$replay:ro" -e SIX_REPLAY="$replay")   # a layout with "replay"
# the container ends by itself too: the time limit inside, and bench.py when the heartbeat below stops (this script gone)
date +%s > "$out/heartbeat"
printf '%q ' "$@" > "$out/args.txt"
cid=$(docker run -d --rm --init --name "$box" --label owner=sfnx-six --network none --user "$(id -u):$(id -g)" \
    --memory "${mem}g" --memory-swap "${mem}g" --pids-limit 4096 --ulimit memlock=-1 --ulimit core=0 --shm-size 6g \
    --cpuset-cpus 0-71 --cpuset-mems 0-1 "${dev[@]}" \
    -v "$base/trees/$tree:/tree:ro" -v "$here:/six:ro" -v "$venv:$venv:ro" -v "$models:$models:ro" -v "$out:/out" -w /tree \
    -e SIX_MODEL="$model" -e SIX_DRAFT="$draft" \
    -e HOME=/tmp -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e PYTHONDONTWRITEBYTECODE=1 \
    "$image" bash -c 'timeout -k 15 "$1" "$2" /six/bench.py "${@:3}" > /out/bench.log 2>&1; echo $? > /out/status' \
    _ "$limit" "$venv/bin/python" "$@" 9>&-) || { why="docker run failed"; cid=""; exit 1; }
say "container ${cid:0:12}, at most $minutes min, $mem GiB"
# holds the lock (fd 9) for as long as the container runs, so a killed run.sh does not hand the cards over early; the
# container then ends within ~20 s (its heartbeat), and the lock with it
(
    trap '' INT TERM HUP
    while [[ "$(docker inspect -f '{{.State.Running}}' "$cid" 2> /dev/null)" == true ]]; do sleep 1; done
) < /dev/null > /dev/null 2>&1 &

bad=0
why=""
while :; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$cid" 2> /dev/null)" != true ]]; then
        why="bench ended, exit $(cat "$out/status" 2> /dev/null || echo '?')"
        break
    fi
    date +%s > "$out/heartbeat"
    if t=$(smi timestamp,index,temperature.gpu,utilization.gpu,power.draw,memory.used,clocks.sm) && [[ $(wc -l <<< "$t") == "${#cards[@]}" ]]; then
        bad=0
        echo "$t" >> "$out/gpu.csv"
        max=$(awk -F', ' '{if ($3 + 0 > m) m = $3 + 0} END {print m}' <<< "$t")
        (( max >= hot )) && { why="STOPPED: a card at $max C"; break; }
    else
        (( ++bad >= 3 )) && { why="STOPPED: three sensor readings in a row failed"; break; }
    fi
    avail=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
    echo "$(date +%s) $avail" >> "$out/mem.txt"
    (( avail < min_avail_mib )) && { why="STOPPED: $avail MiB of memory available"; break; }
    (( $(df --output=avail / | tail -1) < min_disk_kib )) && { why="STOPPED: under 16 GB free on /"; break; }
    (( SECONDS - start > limit )) && { why="STOPPED: the time limit"; break; }
    if [[ -n "${NOWATCH:-}" ]]; then sleep 2
    else
        read -r -t 2 _; rc=$?
        (( rc > 128 || rc == 0 )) || { why="STOPPED: the caller's session closed"; break; }
    fi
done
say "$why"
[[ "$why" == "bench ended, exit 0" ]]
