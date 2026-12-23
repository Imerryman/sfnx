# Two captured agent sessions played again (replay_agents.py), as the Qwen engine's bench played them. /bench/replay is private: it stays on the box.
# FREE=N: replies end where the model ends them, N tokens at most (replay_agents.py). AGENTS=1: the standard agent benchmark after them, on the same load. 12 minutes with the load.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # not proven yet
export FNX_DS41_POOL_POSITIONS=${POOL:-524288} CONV_CACHE_MIB=${CACHE:-6144} FNX_DS41_SERVER_PIPE=${PIPE:-1} SERVE_LIMIT=1000
L=${LABEL:-replay}
python3 /bench/served_steps.py "$L" "1500:python3 /bench/replay_agents.py --set /bench/replay --label $L ${FREE:+--free $FREE} ${PHASES:-}" ${AGENTS:+"1700:python3 /bench/agent_bench.py --label $L"}
say "$L rc=$?"
