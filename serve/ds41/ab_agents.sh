# Two agents through the server at temperature 0.6 (serve_ab.py's agent1 and agent2, agent_turns.py's conversations), with the switches of the first
# push that lets streams go on beside a read (ON=1) and without (ON=0), both with the engine's own time counters. One load an arm, 9 minutes; each arm
# at least twice, turn about. BASE: a folder whose bench/agent is agent_turns.py's set, not agent_set.py's.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # not proven yet
export FNX_DS41_BUSY=1
[[ -n ${REHEARSAL:-} ]] && ON=1 AGENT_TURNS=2
[[ ${ON:-0} == 1 ]] && export FNX_DS41_SERVER_SLOTS=1 FNX_DS41_GRAPH_BY_ROWS=1 FNX_DS41_BULK_BESIDE=8
[[ ${ON:-0} == 1 && ${FETCH:-1} == 1 ]] && export FNX_DS41_FETCH=1 FNX_DS41_DRAFT_FAST=2   # not measured yet: the first to leave out
export MODEL TEMP=0.6 AGENT_TURNS=${AGENT_TURNS:-12} SERVE_LIMIT=1000
L=${LABEL:-agents}; env | grep "^FNX_\|^TEMP\|^CONV\|^AGENT" | sort > "/out/$L.env"
python3 /bench/serve_ab.py "$L" agent1 agent2 > "/out/$L.out" 2>&1
say "$L rc=$?"
