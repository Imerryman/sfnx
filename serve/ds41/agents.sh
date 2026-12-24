# Two coding agents through the server at temperature 0.6: conversations of 133,000 tokens, then short turns, one agent alone and both at once;
# a client that hangs up in the middle of a long read; the held-out and the graded prompts. bench/agent: agent_turns.py. 15 minutes.
source /out/lib.sh
fast_serve
export MODEL TEMP=0.6 AGENT_TURNS=${AGENT_TURNS:-12} SERVE_LIMIT=1000
env | grep "^FNX_\|^TEMP\|^CONV\|^AGENT" | sort > /out/agents.env
python3 /bench/serve_ab.py agents agent1 agent2 cancel held serial > /out/agents.out 2>&1
say "agents rc=$?"
