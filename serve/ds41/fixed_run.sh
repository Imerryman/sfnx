#!/usr/bin/env bash
# Runs with fixed replies, on the host (first_hour8.sh script: the engine in one container, the referee's client in another):
#   fixed_run.sh record SET AGENTS LENGTHS     the parent (fixed.build, the settings in round2/parent.set, the front end's keys in round2/parent.cfg, both one line) writes what it writes; AGENTS: the set's folder in round2/bench. fixed_plan.sh SET N comes next
#   fixed_run.sh play MANIFEST SET WHO N       the N-th load of WHO on SET as MANIFEST has it, its number, build, settings and file of replies from there; then at once: does it count? Exit code 0 only if it does
# MEM: hold.sh's 228g are reached after half an hour of serving, by the pages of the Engram files (161 GB, mapped): from then on the kernel frees memory inside the engine's own page faults, once for 3 s with two agents writing (1224-172334-serve8, 18:01:35). With 244g the box's memory is full first, and it is cleared in the background
cd ~/sfnx-test/ds41-bench || exit; at=$PWD; export BASE=$at/b18 POOL=${POOL:-1179648} MEM=${MEM:-244g}; routes=FNX_EXPERT_ROUTES=/bench/placement/own2.bin
case ${1:-} in
    record) CLIENT="record --set /bench/$3 --lengths $4" AS=rec-$2 LIMIT=${LIMIT:-3400} ADD="$(cat round2/parent.set) FNX_REPLIES_CONFIRM=1 FNX_REPLIES_OUT=/out/replies.txt" bash serve/first_hour8.sh script package "$(cat fixed.build)" 20 $routes "CFG=$(cat round2/parent.cfg)";;
    play) m=$(realpath "$2")
        eval "$(python3 - "$m" "$3" "$4" "$5" <<'P'
import json, shlex, sys
M, (s, who, n) = json.load(open(sys.argv[1])), sys.argv[2:]; b = M["builds"][who]
ids = [k for k, v in M["loads"].items() if (v["set"], v["who"], str(v["n"])) == (s, who, n)]
print("keys=" + shlex.quote(" ".join(f"{k}={json.dumps(v)}" for k, v in {**M["builds"]["parent"]["config"], **b["config"]}.items())))
print(f"id={ids[0]}", f"build={shlex.quote(b['path'])}", f"replies={shlex.quote(M['sets'][s]['at'])}", "settings=" + shlex.quote(" ".join(f"{k}={v}" for k, v in {**M["builds"]["parent"]["set"], **b["set"]}.items())))
P
)"; [[ -n ${id:-} ]] || { echo "no such load in $m"; exit 2; }
        CLIENT="play --load $id --script /scripts/$3/script.json four six two one" AS="$4-$3-$5" LIMIT=${LIMIT:-2400} MOUNT=$replies ADD="$settings FNX_REPLIES_IN=$replies/replies.txt" bash serve/first_hour8.sh script package "$build" 20 $routes "CFG=$keys"; rc=$?
        r=$(ls -td runs/*-"$4-$3-$5" | head -1); python3 -B serve/script_score.py check "$m" "$r" | tee "$r/counts.txt"; [[ $rc == 0 && ${PIPESTATUS[0]} == 0 ]];;
    *) sed -n 2,5p "$0"; exit 2;;
esac
