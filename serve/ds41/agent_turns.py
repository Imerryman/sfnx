"""Conversations shaped like a coding agent's: a system prompt with tools and the repo's guides, files read through a tool until the context
is long, then turns of about 190 new tokens each. serve_ab.py plays them (groups agent1, agent2).

    .venv/bin/python serve/ds41/agent_turns.py OUT_DIR [CONTEXT_TOKENS]        (needs the regex package; default 133000)

OUT_DIR/a.json and b.json share the system prompt and differ in everything after it. Each: messages (up to the first request), outputs (what
the tool, or the user where the model called none, says next, turn by turn), tools."""
import json, random, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "serve/ds41"))
from long_prompts import tok

SYSTEM = """You are a coding agent. You work in one repository through the tools below, one step at a time.

- Before you change something, read the code that decides it, and its tests.
- Say in one or two short sentences what you are about to do, then call one tool. Do not call several at once.
- Quote paths and names exactly as they are in the repository.
- When a command fails, read its output before you try something else.
- When the task is done, say so and what you verified. Keep it short.

The repository's guides follow."""
TASKS = {
    "a": "Long prompts are read more slowly than they should be. Find out how a prompt gets from the server to the cards in this repository, "
         "which settings decide its pace, and what one would have to change. Start by reading the files involved.",
    "b": "I want to add a second model family next to the ones we have. Read how the existing families are kept apart (loading, placement, "
         "the engine's stages, the front end's templates) and tell me what a new one has to provide. Start by reading the files involved."}


def fn(name, text, **props):
    need = [k for k, v in props.items() if not v.pop("optional", False)]
    return {"type": "function", "function": {"name": name, "description": text, "parameters": {"type": "object", "properties": props, "required": need}}}


S = lambda t, **k: dict(type="string", description=t, **k)
TOOLS = [fn("read_file", "Read a file of the repository.", path=S("Path from the repository's root"), offset=dict(type="integer", description="First line, from 1", optional=True),
            limit=dict(type="integer", description="How many lines", optional=True)),
         fn("search", "Search the repository's files with a regular expression.", pattern=S("The expression"), path=S("Directory or file to search in", optional=True)),
         fn("list_dir", "List a directory.", path=S("Path from the repository's root")),
         fn("edit_file", "Replace one exact occurrence of a text in a file.", path=S("Path"), old=S("The text as it is"), new=S("The text to put there")),
         fn("run", "Run a command in the repository and return its output.", command=S("The command line"))]
count = lambda s: len(tok.encode(s, parse_special=False))


def cut(text, most):   # whole lines, at most so many tokens
    out, n = [], 0
    for line in text.splitlines():
        n += count(line + "\n")
        if n > most: break
        out.append(line)
    return "\n".join(out)


def make(name, context, seed):
    rng = random.Random(seed)
    guides = "\n\n".join(f"## {p}\n\n" + (R / p).read_text() for p in ("AGENTS.md", "CONTRIBUTING.md", "README.md", "docs/config.md") if (R / p).exists())
    system = SYSTEM + "\n\n" + cut(guides, 18000)
    messages = [dict(role="system", content=system), dict(role="user", content=TASKS[name])]
    n = count(system) + count(json.dumps(TOOLS)) + count(TASKS[name])
    files = [p for g in ("src/*.cpp", "src/*.cu", "src/*.hpp", "src/*.cuh", "front/*.py", "tools/*.cpp") for p in R.glob(g) if p.stat().st_size > 3000]
    files.sort(key=str), rng.shuffle(files)
    call = 0
    while n < context - 400:
        p = files.pop()
        path = str(p.relative_to(R))
        text = cut(p.read_text(errors="replace"), min(9000, context - 200 - n))
        if not text: break
        messages += [dict(role="assistant", content=f"Next I will read `{path}`.",
                          tool_calls=[dict(id=f"call_{call}", type="function", function=dict(name="read_file", arguments=json.dumps({"path": path})))]),
                     dict(role="tool", tool_call_id=f"call_{call}", content=text)]
        n += count(text) + 60
        call += 1
    outputs = []   # what a search prints
    lines = [f"{p.relative_to(R)}:{i}: {l.strip()}" for p in files[:40] for i, l in enumerate(p.read_text(errors="replace").splitlines(), 1) if len(l.strip()) > 30]
    while len(outputs) < 40:
        at = rng.randrange(len(lines) - 40)
        outputs.append(cut("\n".join(lines[at:at + 40:3]), 195))
    return dict(messages=messages, outputs=outputs, tools=TOOLS), n


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(TASKS):
        d, n = make(name, int(sys.argv[2]) if len(sys.argv) > 2 else 133000, 7 + i)
        (out / f"{name}.json").write_text(json.dumps(d))
        print(name, len(d["messages"]), "messages, about", n, "tokens,", len(d["outputs"]), "turns to come, of", round(sum(count(o) for o in d["outputs"]) / len(d["outputs"])), "tokens")
