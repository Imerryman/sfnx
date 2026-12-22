"""What agent_bench.py plays, frozen once and then used as it is by every run that is to be compared with another.

    uv run --with regex python serve/ds41/agent_set.py OUT_DIR [CONTEXT_TOKENS]        (default 133000)

OUT_DIR gets repo.json (this checkout's text files by path: what the agents' tools read), a.json, b.json and c.json (a session each: messages
up to its first request, tools; they share the system prompt and nothing after it), subs.json (the tasks a session gives its sub-agents)
and set.txt (sizes and a checksum, which every result names)."""
import hashlib, json, sys
from pathlib import Path

import agent_turns
from agent_turns import R, TOOLS, count, make

agent_turns.TASKS["c"] = ("A client that hangs up in the middle of a long read should cost the others nothing. Follow a cancelled request from the "
                          "server's socket down to the cards, say where it is noticed and what is thrown away, and what is not tested about it. "
                          "Start by reading the files involved.")
SUBS = [
    "Find where the number of CPU pool threads is decided and which CPUs they run on. Report the function, the file and the rule in three sentences.",
    "Find out how the front end decides that a request may leave its slot for the solo path. Report the conditions and where they are, in three sentences.",
    "Find what happens to a conversation's K/V when its lane is needed by another request. Report the files and the order of events in three sentences.",
    "Find how a tool call in a model's reply is parsed while it is still being written. Report the class, its states and its file in three sentences.",
    "Find how the experts that stay in VRAM are chosen at the load. Report the inputs, the function and the file in three sentences."]
KEEP = (".py", ".cpp", ".cu", ".hpp", ".cuh", ".inc", ".md", ".sh", ".json", ".toml", "Makefile")
TOPS = ("src", "front", "tools", "serve", "docs", "bench", "Makefile", "README.md", "AGENTS.md", "CONTRIBUTING.md")


def snapshot():
    out = {}
    for top in TOPS:
        for p in [R / top] if (R / top).is_file() else sorted((R / top).rglob("*")):
            if p.is_file() and p.name.endswith(KEEP) and "vendor" not in p.parts and p.stat().st_size < 400_000:
                out[str(p.relative_to(R))] = p.read_text(errors="replace")
    return out


if __name__ == "__main__":
    out, size = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 133000
    out.mkdir(parents=True, exist_ok=True)
    said = []
    repo = snapshot()
    (out / "repo.json").write_text(json.dumps(repo))
    said.append(f"repo.json: {len(repo)} files, {sum(map(len, repo.values()))} characters")
    for i, name in enumerate("abc"):
        d, n = make(name, size, 7 + i)
        del d["outputs"]   # the tools answer from repo.json instead
        (out / f"{name}.json").write_text(json.dumps(d))
        said.append(f"{name}.json: {len(d['messages'])} messages, about {n} tokens")
    (out / "subs.json").write_text(json.dumps(SUBS))
    said.append(f"tools: {count(json.dumps(TOOLS))} tokens")
    h = hashlib.sha256()
    for f in sorted(out.glob("*.json")): h.update(f.name.encode() + f.read_bytes())
    said.append(f"set {h.hexdigest()[:12]}")
    (out / "set.txt").write_text("\n".join(said) + "\n")
    print("\n".join(said))
