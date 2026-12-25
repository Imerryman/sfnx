# Ways of choosing drafts against each other, on recorded replies of agents (tools/arms_run.hpp): the same words under each of them, one right after the other from the same state and with the same experts in VRAM, four streams and six in two
# groups. Eight cards, one load. The settings are the served profile's (serve/sfnx-ds41-8card.json) with SET="NAME=VALUE .." over them (without it round two's parent's), but for the experts, which stay where the load put them.
# ARMS="NAME=SETTING+SETTING NAME=..": the ways, today's first and by itself. PLAN: the build's own (rounds of thinking, of calls and of both; docs in arms_run.hpp). Exit 0: every pass came to its end; the tables say the rest.
source "${OUT:-/out}/lib.sh"
P=${PLAN:-$PWD/serve/ds41/draft_arms/plan.txt} A=${ARMS:-R09=FNX_LOOKUP_AGREE=1 R16=FNX_LOOKUP_SUPPORT=1 R03=FNX_DRAFT_EXTRA=1 all=FNX_LOOKUP_AGREE=1+FNX_LOOKUP_SUPPORT=1+FNX_DRAFT_EXTRA=1}
eval "$(python3 -c '
import json, shlex
c = json.load(open("serve/sfnx-ds41-8card.json"))
for k, v in c["env"].items():
    if k not in ("FNX_DS41_ENGRAM", "FNX_DSPARK", "FNX_EXPERT_ROUTES", "FNX_BATCH_TRACE"): print(f"export {k}={shlex.quote(str(v))}")   # (files: where the container has them, env.sh)
')"
export FNX_MAX_CTX=262144 FNX_BATCH_DRAFTS=block FNX_PIPE_GROUPS=2 FNX_DS41_POOL_POSITIONS=${POOL:-1179648}
for x in ${SET-FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1 FNX_DS41_WITNESS_APART=1 FNX_DS41_SHARED_PLANES=1 FNX_DS41_LOADS_FIRST=1 FNX_DS41_WEIGHTS_ONCE=1 FNX_DS41_SHARE_ONE=1 FNX_DS41_LEAN_ATTENTION=1 FNX_DS41_DRAFT_AHEAD=1 FNX_DS41_ADAPT_LEAD=5 FNX_DS41_READ_LINE=2 FNX_DS41_BULK_UNPACK=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_DONE_EARLY=1 FNX_JOIN_AT_ONCE=500 FNX_DS41_H_INSIDE=1 FNX_DS41_TILE_BY_KEY=2048 FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_CPU_US=141,65,22.5,1024}; do export "${x?}"; done
export FNX_DS41_ADAPT=0 FNX_DS41_READ_LINE=0 FNX_BDECODE_TEMP=0.6   # (nothing is read in line here; the words are given, and picked for the cost of it)
arms=- names=today=-
for x in $A; do arms+=,${x#*=} names+=" $x"; done
[[ -n ${REHEARSAL:-} ]] || env | LC_ALL=C sort | grep '^FNX_' > /out/arms.env
timeout "${LAB_LIMIT:-2400}" stdbuf -oL bin/fnx_run "$MODEL" lanes_decode block 256 "arms=$P,$arms" > /out/arms.log 2> /out/arms.err; rc=$?
grep -iE "error|exceed|refus|throw|fail" /out/arms.err /out/arms.log | head -5 | cut -c1-300 >> /out/summary.txt
grep -hE "^arms: " /out/arms.log | while read -r l; do say "$l"; done
# shellcheck disable=SC2086   # (a list)
python3 serve/ds41/arms_table.py /out/arms.log $names > /out/arms.md; t=$?
cat /out/arms.md >> /out/summary.txt
say "draft_arms: lab rc=$rc, table rc=$t, $SECONDS s"
(( rc == 0 && t == 0 ))
