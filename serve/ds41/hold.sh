#!/usr/bin/env bash
# One DeepSeek run on the box's test cards, under the lock everybody shares:
#
#   flock -w 7200 $LOCK serve/ds41/hold.sh NAME BUILD LIMIT_S WORK.sh [VAR=value ...]
#
# It refuses a work script that was not rehearsed (rehearse.sh) with the client and settings now in BASE/bench, or that names a setting BUILD does
# not know.
# BUILD is a checkout's runtime tree (bin/ data/ ref/ front/ serve/), mounted read-only at the prefix it was built for.
# WORK.sh runs in a container without a network, its results in runs/TIME-NAME/ (/out inside); BASE/bench is /bench there.
# It stops at MAX_TEMP, after three failed readings, under 10 GiB of host memory or 15 GB of disk, or at the limit, and
# ends only when every card is back at 0 MiB. If this script dies, a pipe only it holds open closes, the container kills
# itself (3 s, tested with kill -KILL) and the lock, an inherited descriptor, drops with the last process.
# YIELD=1, for work that gives way: /out/yield appears as soon as somebody waits for the lock (served_steps.py and agent_bench.py stop there).
# DATA_GIB=176: what each process in there may have of its own (RLIMIT_DATA: heap and private memory, no mapped files). An engine that grows past it gets no more and ends, long before the box runs out.
# MOUNT=folder,... (read-only, at the same path), SHM=6g, ANY_SETTING=1 (env.sh's and lib.sh's are DeepSeek's): for another model's tree.
# SIDE=script: started beside the container, on the box itself, with the run's folder and the container's name; it is killed with the run.
set -uo pipefail
: "${BASE:=$HOME/sfnx-test/ds41-opus}" "${LOCK:=$HOME/sfnx-test/gpu-test.lock}" "${IMAGE:=sfnx-run:cuda12.9.1}" "${PREFIX:=/opt/sfnx-ds41-opus}"
: "${MODELS:=/mnt/qwen-test/maya-models-2026-12-15}" "${MEM:=228g}" "${NEED_GIB:=232}" "${MAX_TEMP:=81}"
# full UUIDs, node 0's cards first and a 32 GB one first of all (it holds the draft); eight of them for 4+4
: "${CARDS:=GPU-43f1e0fb-ee29-b11f-056d-57304ad63f24,GPU-0b2d9c3f-e910-d71d-ba5f-179790414215,GPU-4c8e6579-dbcb-e44f-cba7-0d1bc1c8048a,GPU-178008ec-f3ee-2692-d124-455bc1f99ae7,GPU-61006ddf-5b71-29d8-fcde-be76254a6279,GPU-ec250723-fa6c-003c-69ea-8ec329f6928c}"
here=$(dirname "$(realpath "$0")") name=$1 build=$(realpath "$2") limit=$3 work=$(realpath "$4"); shift 4
IFS=, read -ra cards <<< "$CARDS"; ncard=${#cards[@]}
out=$BASE/runs/$(date -u +%m%d-%H%M%S)-$name cname=ds41-hold-$$
if flock -n "$LOCK" true; then echo "hold: run me under flock $LOCK"; exit 2; fi
mkdir -p "$out" || exit 2
echo "start $(date +%s.%N)" > "$out/launcher.txt"   # (and its end, with the cards given back: when this run had the box)
say() { printf '%s %s\n' "$(date -u +%T)" "$*" | tee -a "$out/hold.log"; }
smi() { timeout 8 nvidia-smi -i "$CARDS" --query-gpu="$1" --format=csv,noheader,nounits; }
used() { smi memory.used | awk -v n="$ncard" '{s+=$1} END {print NR==n ? s : -1}'; }
avail_gib() { awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
disk_gib() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
waited_for() { awk -v lock=":$(stat -c %i "$LOCK")" '$2 == "->" { for (i = 3; i <= NF; i++) if (substr($i, length($i) - length(lock) + 1) == lock) n++ } END { exit !n }' /proc/locks; }
[[ $(used) == 0 ]] || { say "cards not idle: $(used) MiB"; exit 3; }
(( $(avail_gib) >= NEED_GIB )) || { say "only $(avail_gib) GiB available"; exit 3; }
(( $(disk_gib) >= 17 )) || { say "only $(disk_gib) GiB of disk"; exit 3; }
for f in $(grep -oE '/bench/[A-Za-z0-9_./-]+' "$work" | sort -u); do compgen -G "$BASE$f*" > /dev/null || { say "missing $f"; exit 3; }; done   # or a glob's start
# a setting this build's programs and front end do not know would be ignored without a word, and its arm measured as if it had been on
for n in $([[ -n ${ANY_SETTING:-} ]] || cat "$work" "$here"/{env,lib}.sh "$BASE"/bench/*.env 2> /dev/null | cat - <(printf '%s\n' "$@") | grep -v '^ *#' | grep -ohE '\bFNX_[A-Z0-9_]+' | sort -u); do
    grep -aqwF "$n" "$build"/bin/{fnx_run,sfnx} "$build"/front/*.py || { say "this build knows no $n"; exit 3; }
done
stamp=$("$here/stamp.sh" "$BASE/bench" "$work")
[[ -e $BASE/bench/rehearsed/$stamp ]] || { say "not rehearsed as it is now ($stamp): rehearse.sh first"; exit 3; }
cp "$work" "$out/work.sh"; cp "$here"/{env.sh,entry.sh,lib.sh} "$out/"
printf '%s\n' "$name" "$build" "$limit" "$*" > "$out/args.txt"; (cd "$build" && sha256sum bin/* > "$out/bin.sha256")
dev=(); for c in "${cards[@]}"; do dev+=(--device "nvidia.com/gpu=$c"); done
envs=(); for e in "$@"; do envs+=(--env "$e"); done
for m in ${MOUNT:+${MOUNT//,/ }}; do dev+=(--mount "type=bind,src=$m,dst=$m,readonly"); done
[[ -n ${SHM:-} ]] && dev+=(--shm-size "$SHM")
[[ -n ${DATA_GIB:-} ]] && dev+=(--ulimit "data=$((DATA_GIB << 30)):$((DATA_GIB << 30))")
mkfifo "$out/ctl"
docker run -i --rm --pull=never --name "$cname" --user "$(id -u):$(id -g)" --network none --entrypoint '' --runtime runc --init --stop-timeout 10 \
    --cap-drop ALL --cap-add SYS_NICE --security-opt no-new-privileges --pids-limit 2048 \
    --memory "$MEM" --memory-swap "$MEM" --ulimit memlock=-1 --env HOME=/tmp --env LANG=C.UTF-8 --env MODELS="$MODELS" --env PREFIX="$PREFIX" \
    --env NVIDIA_VISIBLE_DEVICES=void --env "CUDA_VISIBLE_DEVICES=$CARDS" --env CUDA_DEVICE_ORDER=PCI_BUS_ID "${envs[@]}" "${dev[@]}" \
    --mount "type=bind,src=$MODELS,dst=$MODELS,readonly" --mount "type=bind,src=$build,dst=$PREFIX,readonly" \
    --mount "type=bind,src=$BASE/bench,dst=/bench,readonly" --mount "type=bind,src=$out,dst=/out" \
    "$IMAGE" /bin/bash /out/entry.sh < "$out/ctl" > "$out/container.log" 2>&1 &
dpid=$!
exec 9> "$out/ctl"
side=''
if [[ -n ${SIDE:-} ]]; then "$SIDE" "$out" "$cname" > "$out/side.log" 2>&1 9>&- & side=$!; fi
t0=$SECONDS stop='' bad=0 n=0 id='' answers=''
# How often the container has come to its memory limit, and how long everybody in it has waited for memory: at the limit the kernel clears the pages of mapped files inside the engine's own page faults, and it stands still for up to seconds. A load reads the whole model
# through that memory and always comes to it; what counts is the time from when a server answers.
limit_seen() {
    [[ -n $id ]] || id=$(docker inspect -f '{{.Id}}' "$cname" 2> /dev/null); local g=/sys/fs/cgroup/system.slice/docker-$id.scope n w
    [[ -n $id && -r $g/memory.events && -r $g/memory.pressure ]] || return 0
    n=$(awk '$1 == "max" {print $2}' "$g/memory.events") w=$(awk -F'total=' '/^full/ {printf "%d", $2 / 1e5}' "$g/memory.pressure")
    [[ -z $answers ]] && compgen -G "$out/*.ready" > /dev/null && answers="$n $w"
    if [[ -n $answers ]]; then printf 'memory limit reached %s times while serving, everybody waited %s s; before that %s times, %s s\n' $((n - ${answers% *})) "$(tenths $((w - ${answers#* })))" "${answers% *}" "$(tenths "${answers#* }")"
    else printf 'memory limit reached %s times, everybody waited %s s\n' "$n" "$(tenths "$w")"; fi > "$out/limit.txt"
}
tenths() { printf '%d.%d' $(($1 / 10)) $(($1 % 10)); }
trap 'stop=signal' TERM INT HUP PIPE
say "run $name in $cname, out $out, limit ${limit}s, host $(avail_gib) GiB available, disk $(disk_gib) GiB"
echo "t,idx,temp,power,util,mem,sm_mhz" > "$out/gpu.csv"
while kill -0 $dpid 2>/dev/null; do
    if q=$(smi index,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks.sm) && [[ $(wc -l <<< "$q") == "$ncard" ]]; then
        bad=0; sed "s/ //g; s/^/$((SECONDS - t0)),/" <<< "$q" >> "$out/gpu.csv"
        hot=$(cut -d, -f2 <<< "$q" | tr -d ' ' | sort -n | tail -1)
        [[ $hot =~ ^[0-9]+$ ]] || hot=999
        (( hot >= MAX_TEMP )) && stop="temperature $hot C"
    else
        (( ++bad >= 3 )) && stop="nvidia-smi failed $bad times"
    fi
    limit_seen 2> /dev/null
    (( $(avail_gib) < 10 )) && stop="host memory $(avail_gib) GiB"
    (( $(disk_gib) < 15 )) && stop="disk $(disk_gib) GiB"
    (( SECONDS - t0 > limit )) && stop="time limit"
    if [[ -n ${YIELD:-} && ! -e $out/yield ]] && waited_for; then date -u +%T > "$out/yield"; say "somebody waits for the cards"; fi
    if (( n++ % 15 == 0 )); then say "t=$((SECONDS - t0)) hot=${hot:-?}C avail=$(avail_gib)G" || stop=output; fi
    [[ -n $stop ]] && break
    sleep 4 & wait $!
done
[[ -n $stop ]] && say "stopping: $stop"
exec 9>&-
if kill -0 $dpid 2>/dev/null; then docker stop -t 10 "$cname" > /dev/null 2>&1; fi
wait $dpid; rc=$?
# a work script ends with what its last command says: a part it wrote down as failed (NAME rc=3) fails the run all the same
[[ $rc == 0 ]] && f=$(grep -oE '(^| )rc=([1-9][0-9]*|limit)' "$out/summary.txt" 2> /dev/null | tr -d '\n') && [[ -n $f ]] && { rc=3; say "parts that failed:$f"; }
[[ -n $side ]] && { kill $side 2> /dev/null; wait $side 2> /dev/null; }
for _ in $(seq 30); do u=$(used); [[ $u == 0 ]] && break; sleep 2; done
rm -f "$out/ctl"
[[ -s $out/limit.txt ]] && ! grep -q "reached 0 times" "$out/limit.txt" && say "$(cat "$out/limit.txt")"
say "done rc=$rc stop='${stop}' after $((SECONDS - t0))s; $ncard cards ${u} MiB; host $(avail_gib) GiB available, disk $(disk_gib) GiB"
echo "$rc" > "$out/rc"; echo "end $(date +%s.%N)" >> "$out/launcher.txt"
[[ $u == 0 ]] || exit 4
exit $rc
