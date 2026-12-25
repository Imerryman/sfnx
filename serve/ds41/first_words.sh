#!/usr/bin/env bash
# first_words.sh WHO N MOMENTS (on the host, in ~/sfnx-test/ds41-bench): one load of the test of first words over many starting moments (first_words.py, 35 minutes): WHO is parent or a side of a planned final, with exactly the build, settings and config that its manifest has, on the replies recorded for it. MOMENTS: 1-8. first_judge.py holds the loads against each other.
#   first_words.sh lay       lays out first/ beside round2/: the same client folder, but first_words.py is started in script_bench.py's place, and that one lies beside it as final_client.py
# MANIFEST, OF: another plan and set than the final's second one; MORE: further arguments of first_words.py (a rehearsal's)
cd ~/sfnx-test/ds41-bench || exit; unset MEM POOL LIMIT MOUNT ADD CLIENT SET CFG FROM PHASES AS BASE SIDE YIELD SHM DATA_GIB ANY_SETTING CARDS; at=$PWD m=${MANIFEST:-round2/final/freeze-2/manifest.json} of=${OF:-two}
if [[ ${1:-} == lay ]]; then
    rm -rf first/bench; mkdir -p first/bench "first/scripts/$of" first/clients; for x in agent_bench.py site; do [[ -e round2/bench/$x ]] && cp -r "round2/bench/$x" first/bench/; done
    cp round2/bench/script_bench.py first/bench/final_client.py; cp serve/first_words.py first/bench/script_bench.py; cp "round2/scripts/$of/script.json" "first/scripts/$of/"; sha256sum first/bench/*.py "first/scripts/$of/script.json" | cut -c1-16,65-; exit
fi
who=${1:?parent, or a side} n=${2:?which of its loads} mom=${3:?1-8}; export BASE=$at/b18 POOL=1179648 MEM=${MEM:-244g} ROUND2=$at/first CLIENT_CPUS=${CPUS:-17,53,35,71}
eval "$(python3 - "$m" "$of" "$who" <<'P'
import json, shlex, sys
M, s, who = json.load(open(sys.argv[1])), *sys.argv[2:]; p, b = M["builds"]["parent"], M["builds"][who]
print("keys=" + shlex.quote(" ".join(f"{k}={json.dumps(v)}" for k, v in {**p["config"], **b["config"]}.items())), f"build={shlex.quote(b['path'])}", f"replies={shlex.quote(M['sets'][s]['at'])}", "settings=" + shlex.quote(" ".join(f"{k}={v}" for k, v in {**p["set"], **b["set"]}.items())), "want=" + b["sfnx"])
P
)"; [[ -n ${build:-} ]] || { echo "no such side in $m"; exit 2; }
CLIENT="--script /scripts/$of/script.json --load $who-$n --moments $mom ${MORE:-}" AS="first-$who-$n" LIMIT=${LIMIT:-2900} MOUNT=$replies ADD="$settings FNX_REPLIES_IN=$replies/replies.txt" bash serve/first_hour8.sh script package "$build" 20 FNX_EXPERT_ROUTES=/bench/placement/own2.bin "CFG=$keys"; rc=$?
r=$(ls -td runs/*-"first-$who-$n" | head -1); [[ $(cut -c1-64 "$r/ran.txt" | head -1) == "$want"* ]] || { echo "another program ran than the planned one"; rc=1; }; tail -3 "$r/summary.txt" | cut -c1-200; cat "$r/limit.txt" 2> /dev/null; exit "$rc"
