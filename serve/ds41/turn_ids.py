"""An agent's conversation as serve_ab.py played it, for the lab's `turns=` run: its tokens, and where each turn's read begins and ends.

    .venv/bin/python serve/ds41/turn_ids.py OUT AGENT_DIR RUN.jsonl NAME [TURNS]        (needs the regex and jinja2 packages)

NAME is a conversation of agent_turns.py (AGENT_DIR/NAME.json), RUN.jsonl what serve_ab.py's groups agent1 and agent2 wrote about it. OUT.bin holds
the tokens of its last request, OUT.cuts a line a turn: how many tokens the engine held when the request came, and how many it had to hold before
the first new one could be made. What lies between a line's end and the next one's start is the model's own."""
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "tools"))
from ids_prompt import ds41_ids, write_prompt

out, folder, log, name = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
most = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
d = json.loads((folder / f"{name}.json").read_text())
rows = {}
for line in log.read_text().splitlines():
    r = json.loads(line)
    if r["label"][:len(name)] == name and r["label"][len(name):].isdigit() and "error" not in r: rows[int(r["label"][len(name):])] = r
messages, cuts, ids, before = list(d["messages"]), [], None, []
for at in range(min(most, len(rows))):
    r = rows[at]
    ids = ds41_ids(dict(messages=messages, tools=d["tools"], reasoning_effort="none", chat_template_kwargs={"enable_thinking": False}))
    if len(ids) != r["prompt"]: raise SystemExit(f"turn {at}: {len(ids)} tokens, the server read {r['prompt']}")
    if cuts and ids[:len(before)] != before: raise SystemExit(f"turn {at} does not go on from turn {at - 1}")
    cuts.append((r["cached"] if at else 0, len(ids) - 1))
    before = ids
    whole = r["finish"] == "tool_calls"   # as serve_ab.py's Agent.turn sends it back
    messages.append(dict(role="assistant", content=r["text"] or None, tool_calls=r["calls"]) if whole else dict(role="assistant", content=r["text"] or "(cut off)"))
    for c in r["calls"] if whole else [None]:
        messages.append(dict(role="tool", tool_call_id=c["id"], content=d["outputs"][at]) if c else dict(role="user", content=d["outputs"][at]))
write_prompt(out.with_suffix(".bin"), ids)
out.with_suffix(".cuts").write_text("".join(f"{a} {b}\n" for a, b in cuts))
print(f"{len(cuts)} turns; reads of", *[b - a for a, b in cuts])
