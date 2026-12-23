# DeepSeek as it would serve, on six cards or eight: slots for everybody, short reads beside writers, longer pieces of a long read, all drafts' savings. The agent benchmark
# (two agents, two beside a third one's long read, three, sub-agents), then the two captured sessions with whole replies on the same load. The build's
# serve/sfnx-ds41.json needs giveway_new_tokens. The model of 2026-12-23 for eight cards: about 85 tok/s for two, no first word over 5 s, three sub-agents
# done within 35 s, 66 tok/s for the captured pair. 30 minutes. PLAIN=1: none of these switches. NEXT_FIRST=0: without it (six cards: it does nothing there). POOL: 786432 on eight.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # not proven yet
[[ -n ${PLAIN:-} ]] || export FNX_DS41_SERVER_SLOTS=1 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_SHARED=${SHARED:-2048} FNX_DS41_FETCH=1 FNX_DS41_DRAFT_FAST=2 FNX_DS41_NEXT_FIRST=${NEXT_FIRST:-1}
export FNX_DS41_BUSY=1
export FNX_DS41_POOL_POSITIONS=${POOL:-524288} CONV_CACHE_MIB=${CACHE:-6144} FNX_DS41_SERVER_PIPE=1 SERVE_LIMIT=1000
for x in ${SET:-}; do export "${x?}"; done   # a run's own last, over all of these: SET="FNX_DS41_BULK_BESIDE=0 ..."
L=${LABEL:-candidate} TURNS=${TURNS:-8}; [[ -n ${REHEARSAL:-} ]] && TURNS=2
python3 /bench/served_steps.py "$L" "1700:python3 /bench/agent_bench.py --label $L --turns $TURNS ${PHASES:-}" "1500:python3 /bench/replay_agents.py --set /bench/replay --label $L-pair --free ${FREE:-4000}"; rc=$?
say "$L rc=$rc $(tail -1 /bench/agent/set.txt)"
exit $rc
