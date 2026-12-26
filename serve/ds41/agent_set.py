"""What agent_bench.py plays, frozen once and then used as it is by every run that is to be compared with another.

    uv run --with regex python serve/ds41/agent_set.py OUT_DIR [CONTEXT_TOKENS]        (default 133000)

OUT_DIR gets repo.json (this checkout's text files by path: what the agents' tools read), a.json, b.json and c.json (a session each: messages
up to its first request, tools, and how long the tools' answers may be from there on; they share the system prompt and nothing after it),
subs.json (the tasks a session gives its sub-agents) and set.txt (sizes and a checksum, which every result names).

The agent of the history thinks before it acts, as captured ones do. A model goes on as it finds itself: after a history without a thought in it, it
wrote the same short call turn after turn, 78 tokens at 131 tok/s, where one that thinks writes 170 at 56 (set b1a58c206833, 2026-12-22)."""
import hashlib, json, random, re, sys
from pathlib import Path

from agent_bench import Repo
from agent_turns import R, SYSTEM, TOOLS, count, cut

TASKS = {
    "a": "Long prompts are read more slowly than they should be. Find out how a prompt gets from the server to the cards in this repository, which "
         "settings decide its pace, and what one would have to change. Start by reading the files involved.",
    "b": "I want to add a second model family next to the ones we have. Read how the existing families are kept apart (loading, placement, the engine's "
         "stages, the front end's templates) and tell me what a new one has to provide. Start by reading the files involved.",
    "c": "A client that hangs up in the middle of a long read should cost the others nothing. Follow a cancelled request from the server's socket down "
         "to the cards, say where it is noticed and what is thrown away, and what is not tested about it. Start by reading the files involved."}
SUBS = [
    "Find where the number of CPU pool threads is decided and which CPUs they run on. Report the function, the file and the rule in three sentences.",
    "Find out how the front end decides that a request may leave its slot for the solo path. Report the conditions and where they are, in three sentences.",
    "Find what happens to a conversation's K/V when its lane is needed by another request. Report the files and the order of events in three sentences.",
    "Find how a tool call in a model's reply is parsed while it is still being written. Report the class, its states and its file in three sentences.",
    "Find how the experts that stay in VRAM are chosen at the load. Report the inputs, the function and the file in three sentences."]
THOUGHTS = [   # {p}: the file or folder it turns to, {q}: the one before, {k}, {l}: names from the one before
    "{q} only declares {k}; what decides it must be where it is called.", "So {k} is set before {l} runs. That answers half of it.", "I expected {k} to be a setting, but it is a constant here.",
    "Let me not guess: {p} should show who owns this.", "There are two paths, and {q} takes the slower one unless {k} is there.", "The comment above {k} says why, but not what happens when it fails.",
    "I still do not know what {l} does with an empty list. Worth keeping in mind.", "{q} hands this on without looking at it, so the check has to come later.",
    "Before I say anything about the order, I should see {p}.", "This is longer than I thought. The part that matters is around {k}.", "Hmm, {k} appears in two places with different defaults. One of them must win.",
    "If {l} waits here, everything behind it waits too. That would explain a lot.", "{p} is next: it is the only other file that mentions {k}.", "Nothing in {q} throws, so an error must be a return value somewhere.",
    "I had it the wrong way round: {l} calls {k}, not the reverse.", "The names are close, {k} and {l}, but they count different things.", "Good, that is the boundary between the two halves. Now the other side of it.",
    "What {q} calls a row is not what the docs call a row. I will use the docs' word.", "I want the test for this rather than the code, since the test says what was meant.", "Let me check {p} before I believe that.",
    "{k} is only read once, at the start, so changing it later does nothing.", "That leaves the question of who frees it.", "The interesting case is when both are true, and {q} does not say.",
    "A quick look at {p} will tell whether this is still used.", "So far: it comes in through {q}, gets cut into pieces, and {k} decides how large they are.", "I should look at how {l} is built before going on.",
    "This part is only for the other model. I can skip it.", "It is guarded by a lock, so the order is the order of arrival.", "I would have put this in {p}. Let me see whether it is there as well."]
SAYS = ["", "", "", "", "", "Now `{p}`.", "That is where it starts. `{p}` next.", "I will look at who calls it.", "Checking `{p}`.", "One more place to look before I sum up."]
CAPS = [430, 1840, 430, 3610, 1840, 430, 4920, 1840]   # characters a tool's answer has, turn by turn: 130, 560, 1,100 and 1,500 new tokens, as often as two captured sessions had them (median 560)
KEEP = (".py", ".cpp", ".cu", ".hpp", ".cuh", ".inc", ".md", ".sh", ".json", ".toml", "Makefile")
TOPS = ("src", "front", "tools", "serve", "docs", "bench", "Makefile", "README.md", "AGENTS.md", "CONTRIBUTING.md")


def snapshot():
    out = {}
    for top in TOPS:
        for p in [R / top] if (R / top).is_file() else sorted((R / top).rglob("*")):
            if p.is_file() and p.name.endswith(KEEP) and "vendor" not in p.parts and p.stat().st_size < 400_000:
                out[str(p.relative_to(R))] = p.read_text(errors="replace")
    return out


def session(name, system, repo, context, seed):
    """The history of an agent at work: files read whole, searches, a look at a folder, a thought before each."""
    rng, tools = random.Random(seed), Repo(repo)
    messages = [dict(role="system", content=system), dict(role="user", content=TASKS[name])]
    n = count(system) + count(json.dumps(TOOLS)) + count(TASKS[name])
    files = [f for f in repo if f.startswith(("src/", "front/", "tools/", "docs/")) and f.endswith((".cpp", ".cu", ".hpp", ".cuh", ".py", ".md")) and len(repo[f]) > 3000]
    rng.shuffle(files)
    names = lambda f: rng.sample(x, 2) if len(x := sorted(set(re.findall(r"\b[a-z]+_[a-z_]{3,}\b", repo[f])))) > 1 else ["it", "that"]
    left, at, step = [], files[0], 0
    know, asked = names(files[0]), set()
    while n < context - 500:
        kind = rng.choices(("read_file", "search", "list_dir"), (6, 3 * (know[0] not in asked), 1))[0]
        f = files.pop()
        if kind == "read_file": args, answer = {"path": f}, cut(repo[f], min(9000, context - 300 - n))
        elif kind == "search": args, answer = {"pattern": know[0]}, None
        else: args, answer = {"path": str(Path(f).parent)}, None
        if answer is None:
            answer = tools.answer(kind, json.dumps(args), 2200)
            files.insert(rng.randrange(len(files)), f)
        if not left: left = rng.sample(THOUGHTS, len(THOUGHTS))
        fill = dict(p=args.get("path") or files[-1], q=at, k=know[0], l=know[1])
        think = " ".join(left.pop() for _ in range(min(len(left), rng.choice((1, 2, 2, 3, 4))))).format(**fill)
        messages += [dict(role="assistant", content=rng.choice(SAYS).format(**fill) or None, reasoning_content=think,
                          tool_calls=[dict(id=f"call_{step}", type="function", function=dict(name=kind, arguments=json.dumps(args)))]),
                     dict(role="tool", tool_call_id=f"call_{step}", content=answer)]
        n += count(answer) + count(think) + 70
        step += 1
        if kind == "read_file": at, know = f, names(f)
        elif kind == "search":
            asked.add(know[0])
            know = know[::-1]
    k = 3 * list(TASKS).index(name)   # each session at another place of the round
    return dict(messages=messages, tools=TOOLS, caps=CAPS[k:] + CAPS[:k]), n


if __name__ == "__main__":
    out, size = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 133000
    out.mkdir(parents=True, exist_ok=True)
    said, repo = [], snapshot()
    system = SYSTEM + "\n\n" + cut("\n\n".join(f"## {p}\n\n" + repo[p] for p in ("AGENTS.md", "CONTRIBUTING.md", "README.md", "docs/config.md") if p in repo), 18000)
    (out / "repo.json").write_text(json.dumps(repo))
    said.append(f"repo.json: {len(repo)} files, {sum(map(len, repo.values()))} characters")
    for i, name in enumerate(TASKS):
        d, n = session(name, system, repo, size, 7 + i)
        (out / f"{name}.json").write_text(json.dumps(d))
        said.append(f"{name}.json: {len(d['messages'])} messages, about {n} tokens")
    (out / "subs.json").write_text(json.dumps(SUBS))
    h = hashlib.sha256()
    for f in sorted(out.glob("*.json")): h.update(f.name.encode() + f.read_bytes())
    said.append(f"set {h.hexdigest()[:12]}")
    (out / "set.txt").write_text("\n".join(said) + "\n")
    print("\n".join(said))
