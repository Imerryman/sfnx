"""The fixed texts of the speed test and the routing run: six coding tasks, four that are not, two long reads, two agent sessions, and two reads
of an exact length.

    python3 serve/flash/prompts.py OUT.json

The tasks are the ones DeepSeek's expert picks were recorded on, so the two models can be compared text by text. The long reads and the agent
sessions quote this repository. Everything here was written for tests; nothing comes from anyone's traffic."""
import json, random, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
ONLY = "Return only complete Python code with the requested public names. No Markdown, no explanations. "
CODE = {
    "lru": "Write a Python class LRUCache(capacity) with get(key) and put(key, value), both O(1), built on a dict and a doubly linked list you write yourself. "
           "Include a short docstring for each method and raise ValueError for a capacity below one.",
    "csv": "Write a C function `int parse_csv_line(const char *line, char ***fields)` that splits one CSV line into newly allocated fields, handling quoted "
           "fields, doubled quotes and empty fields. Return the field count, or -1 on a malformed line. Also write free_fields.",
    "rust": "Implement in Rust a fixed-size ring buffer `RingBuffer<T, const N: usize>` with push (overwriting the oldest), pop, len, is_full and an iterator "
            "from oldest to newest. Add unit tests for wrap-around.",
    "js": "Write a dependency-free JavaScript function debounceAsync(fn, ms) that returns a debounced function whose promise resolves with the result of the "
          "call that finally ran. Calls superseded by a later one should resolve with the same result. Then describe one edge case.",
    "toposort": ONLY + "Implement toposort(nodes, edges). Nodes are strings; edges are (source,target) pairs. Return a topological order choosing the "
                "lexicographically smallest currently available node each step. Duplicate edges count once. Include isolated nodes. Raise ValueError on a "
                "cycle or any edge naming an unknown node. Do not mutate inputs.",
    "edits": ONLY + "Implement apply_edits(text, edits). Each edit is (start,end,replacement), referring to Python string indices in the ORIGINAL text, with "
             "0 <= start < end <= len(text). Return the result of all edits. Edits may arrive unsorted; adjacent ranges are allowed; overlapping ranges or "
             "invalid bounds raise ValueError. Empty edits returns text. Preserve inputs. Unicode indices are character indices, not bytes.",
}
PROSE = {
    "tides": "Explain to a curious twelve-year-old why there are two high tides a day and not one. Use an everyday comparison and avoid formulas.",
    "letter": "Write a polite but firm letter to a landlord about a heating system that has failed three times this winter. Mention that repairs were promised "
              "twice, ask for a permanent fix within ten days, and keep it under 250 words.",
    "story": "Write the opening scene of a short story set in a lighthouse during its last week of operation. Two characters, no names, and the weather must "
             "matter to what happens.",
    "plan": "A small bakery sells 180 loaves a day at 4.50 each, with ingredient costs of 1.20 a loaf and fixed costs of 9,000 a month. The owner is thinking of "
            "opening on Sundays. List what to find out before deciding, and work through a break-even estimate with sensible assumptions.",
}
SYSTEM = """You are a coding agent. You work in one repository through the tools below, one step at a time.

- Before you change something, read the code that decides it, and its tests.
- Say in one or two short sentences what you are about to do, then call one tool. Do not call several at once.
- Quote paths and names exactly as they are in the repository.
- When a command fails, read its output before you try something else.
- When the task is done, say so and what you verified. Keep it short.

The repository's guides follow."""
TASKS = {
    "agent_a": "Long prompts are read more slowly than they should be. Find out how a prompt gets from the server to the cards in this repository, which settings "
               "decide its pace, and what one would have to change. Start by reading the files involved.",
    "agent_b": "I want to add a second model family next to the ones we have. Read how the existing families are kept apart (loading, placement, the engine's "
               "stages, the front end's templates) and tell me what a new one has to provide. Start by reading the files involved.",
}


def tool(name, text, need, **props):
    return dict(type="function", function=dict(name=name, description=text, parameters=dict(type="object", properties=props, required=need)))


def text(what): return dict(type="string", description=what)


TOOLS = [
    tool("read_file", "Read a file of the repository.", ["path"], path=text("Path from the repository's root"),
         offset=dict(type="integer", description="First line, from 1"), limit=dict(type="integer", description="How many lines")),
    tool("search", "Search the repository's files with a regular expression.", ["pattern"], pattern=text("The expression"), path=text("Directory or file")),
    tool("edit_file", "Replace one exact occurrence of a text in a file.", ["path", "old", "new"], path=text("Path"), old=text("The text as it is"),
         new=text("The text to put there")),
    tool("run", "Run a command in the repository and return its output.", ["command"], command=text("The command line")),
]


EXACT = {"read4k": (4096, 20000, 9), "read32k": (32768, 160000, 10)}   # tokens (speed.py cuts them out of the files), characters, seed
QUESTION = ("That was the last file. Which functions above decide how much memory a card needs, and what would you look at first if a load ran out of it? Name "
            "each function with its file, say in one sentence what it decides, and put the most important one first. Do not repeat code. If two functions decide "
            "the same thing in different places, say so, and name the one you would keep. Keep the whole answer under 300 words.")


def lines(p, most):   # whole lines, at most so many characters
    out, n = [], 0
    for line in p.read_text(errors="replace").splitlines():
        n += len(line) + 1
        if n > most: break
        out.append(line)
    return "\n".join(out)


def session(name, chars, seed):
    """a system prompt with the guides, files read through a tool until the context is long, and what the tool says in the turns to come"""
    rng = random.Random(seed)
    system = SYSTEM + "\n\n" + "\n\n".join(f"## {p}\n\n{lines(R / p, 6000)}" for p in ("AGENTS.md", "README.md", "docs/config.md") if (R / p).exists())
    messages = [dict(role="system", content=system), dict(role="user", content=TASKS[name])]
    files = sorted(p for g in ("src/*.cpp", "src/*.cu", "src/*.hpp", "front/*.py") for p in R.glob(g) if p.stat().st_size > 6000)
    rng.shuffle(files)
    n = len(system)
    for call in range(99):
        if n > chars: break
        body = lines(files[call], 7000)
        path = str(files[call].relative_to(R))
        messages += [dict(role="assistant", content=f"Next I will read `{path}`.", tool_calls=[
                         dict(id=f"call{call:05d}", type="function", function=dict(name="read_file", arguments=json.dumps(dict(path=path))))]),
                     dict(role="tool", tool_call_id=f"call{call:05d}", content=body)]
        n += len(body)
    found = [f"{p.relative_to(R)}:{i}: {s.strip()}" for p in files[-30:] for i, s in enumerate(p.read_text(errors="replace").splitlines(), 1) if len(s.strip()) > 30]
    says = []
    for _ in range(12):
        at = rng.randrange(len(found) - 24)
        says.append("\n".join(found[at:at + 24:3])[:700])
    return dict(messages=messages, tools=TOOLS, says=says)


def files(chars, seed):
    """files of this repository one after the other, then a question about them"""
    P = sorted(p for g in ("src/*.cpp", "src/*.cu", "src/*.hpp", "front/*.py") for p in R.glob(g) if p.stat().st_size > 6000)
    random.Random(seed).shuffle(P)
    out, n = ["Read these files of a repository. A question follows the last one."], 0
    for p in P:
        if n > chars: break
        out.append(f"## {p.relative_to(R)}\n\n```\n{lines(p, 12000)}\n```"); n += len(out[-1])
    return "\n\n".join((*out, QUESTION))


def main():
    ask = lambda t: dict(messages=[dict(role="user", content=t)])
    now = dict(after="[THINK][/THINK]")   # an empty thought: Flash's template cannot switch thinking off, and these are to be code and prose from the first token
    out = {n: dict(kind="code", **now, **ask(t)) for n, t in CODE.items()} | {n: dict(kind="prose", **now, **ask(t)) for n, t in PROSE.items()}
    out["long_doc"] = dict(kind="read", **ask("Summarise the following settings reference for an operator who has five minutes. Group the settings by purpose.\n\n"
                                              + (R / "docs/config.md").read_text()[:9000]))
    out["long_py"] = dict(kind="read", **ask("Review this Python code. List the three riskiest parts, with the line that worries you and a safer version.\n\n"
                                             + (R / "front/server.py").read_text()[60000:69000]))
    out["agent_a"] = dict(kind="agent", **session("agent_a", 27000, 7))
    out["agent_b"] = dict(kind="agent", **session("agent_b", 27000, 8))
    for n, (tokens, chars, seed) in EXACT.items(): out[n] = dict(kind="read", tokens=tokens, **ask(files(chars, seed)))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    for n, p in out.items(): print(f"{n:9} {p['kind']:5} {len(p['messages']):3} messages, about {len(json.dumps(p['messages'])) // 4} tokens")


if __name__ == "__main__":
    main()
