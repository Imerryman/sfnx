# FNX_DS41_BALANCE (docs/config.md) on the slice that its card names: four recorded agents with frequent restarts and replies of mixed lengths, off, on, on, off in one load, the same requests and replies in every pass and the experts where the load put
# them. Eight cards, about 22 minutes. SET="NAME=VALUE ..": settings over the served profile's, KEYS='name=json ..': its front end's; without them round two's parent's. Exit 0: the load counts, and the last lines of the summary say passed or failed. 1: void.
source "${OUT:-/out}/lib.sh"
L=${LABEL:-balance}
SET=${SET-FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_ADAPT_LEAD=5 FNX_DS41_READ_LINE=2 FNX_DS41_BULK_UNPACK=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DONE_EARLY=1 FNX_JOIN_AT_ONCE=500 FNX_DS41_H_INSIDE=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_CPU_US=141,65,22.5,1024}
KEYS=${KEYS-giveway_wake=true reads_in_order=true}
if [[ -n ${REHEARSAL:-} ]]; then   # (no cards there: eight that nvidia-smi would name)
    mkdir -p /tmp/fake; printf '#!/bin/sh\n[ "${1#*memory}" = "$1" ] && M= || M=", 32768, 100, 0"\n' > /tmp/fake/nvidia-smi
    for i in 0 1 2 3 4 5 6 7; do echo "echo \"$i, GPU-0000000$i-0000-4000-8000-000000000000\$M\"" >> /tmp/fake/nvidia-smi; done
    chmod +x /tmp/fake/nvidia-smi; export PATH=/tmp/fake:$PATH
fi
echo 0 > "$OUT/balance.now"   # (ALL=1 in a rehearsal: every request, each prompt looked up in the replies file)
python3 - "$OUT" "$L" "$PWD/serve/ds41/balance/replies.txt" "${SET:-}" "${KEYS:-}" "${POOL:-1179648}" <<'PY'
import json, sys
out, label, replies, add, keys, pool = sys.argv[1:]
c = json.load(open("serve/sfnx-ds41-8card.json")); c["env"].pop("FNX_BATCH_TRACE", None)
c["env"].update(x.split("=", 1) for x in add.split()); c.update((k, json.loads(v)) for k, v in (x.split("=", 1) for x in keys.split()))
c["env"].update(FNX_DS41_POOL_POSITIONS=pool, FNX_DS41_ADAPT="0", FNX_DS41_BALANCE=out + "/balance.now", FNX_DS41_BALANCE_LOG="1", FNX_REPLIES_IN=replies, FNX_REPLIES_CONFIRM="1")
json.dump(c, open(f"{out}/{label}.profile.json", "w"), indent=1)
PY
env -i PATH="$PATH" HOME="$HOME" LANG="${LANG:-C.UTF-8}" ${REHEARSAL:+REHEARSAL="$REHEARSAL"} ${ALL:+ALL="$ALL"} CONFIG="$OUT/$L.profile.json" SERVE_LIMIT=900 \
    python3 /bench/served_steps.py "$L" "1700:python3 $PWD/serve/ds41/balance_play.py $L $OUT"; rc=$?
given=$(grep -o 'replies from the file: [0-9]* of [0-9]* requests, [0-9]* tokens; not in it: [0-9]*' "$OUT/$L.engine.log" | tail -1)
[[ -n ${REHEARSAL:-} || $given == *"not in it: 0" ]] || rc=1
grep -q 'another one: THIS FILE\|this load is void\|fixed reply cut short' "$OUT/$L.engine.log" && rc=1
python3 serve/ds41/balance_table.py "$L" "$OUT" > "$OUT/$L.md"; t=$?
cat "$OUT/$L.md" >> "$OUT/summary.txt"
[[ -n ${REHEARSAL:-} ]] && t=0   # (the stand-in begins no windows)
say "$L: ${given:-no word on the replies}; served_steps rc=$rc, table rc=$t, $SECONDS s"
(( rc == 0 && t == 0 ))
