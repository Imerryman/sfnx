"""The standard agent benchmark: coding agents at ~133k tokens of context with short turns, one, two and three at once, and one that starts
sub-agents. It is a client of a running server (OpenAI's chat API), so the same file measures any build, any model, any day.

    agent_bench.py --url http://127.0.0.1:8097 --out /out --label std [--set /bench/agent] [--think high] [--turns 12] [PHASE...]

The sessions come from agent_set.py. Every reply goes into its session's history as a client sends it back, thinking included, and the tool it
calls is answered from the set's repo.json, about 190 tokens at a time: a conversation that makes sense, whose replies differ. Phases, in the
order given (default: all):

  open-a, open-b    a session's first request alone: the long read      one-a, one-b, one-c   a session's next turns alone
  two               a and b at once                                     beside   c's long read arrives while a and b go on with their turns
  three             a, b and c at once                                  fan3, fan5   a starts so many sub-agents, new conversations on its
                                                                        system prompt, four turns each and a report; then a reads the reports
and only when asked for:
  returns1, returns2   a gets a tool's answer of about 190 tokens every --every seconds, as if its tools took that long, while b (and c) write at length: the figures
                       are a's, the writers' speed and longest gap beside them
  open-d, open-e, open-f, four, five, six   as many long sessions, --turns each or for --secs: d, e and f are a, b and c from another place on,
                       the same length, sharing only the system prompt and the task

p95: nineteen in twenty stay within it. turns an hour: finished in the time every one of them was at it.
LABEL.turns.jsonl has a line a request, LABEL.phases.jsonl one a phase, summary.txt the same in words. first: from the request to the first piece
of the reply, whatever it is (seen: to the first text or call after the thinking). speed: tokens after the first over the time they took.
turn: to the last piece; of 100 tokens: at the medians, whatever a run happened to write. total: tokens all sessions wrote a second while every
one of them was at it, reads included. work: that against each session alone, 1.0 when two get no more done than one after the other would, once
by tokens and once by turns of 100. pause: the longest wait between two pieces of one reply. With --engine-log the engine's own lines of a phase
are added up: what the cards waited for the CPU, by stage."""
import argparse, http.client, json, os, re, statistics as st, sys, threading, time, urllib.parse
from pathlib import Path

try: import regex   # its searches can be given up
except ImportError: regex = None
CAP = 640          # characters a tool answers with, about 190 tokens of code, where the session does not say (its caps, turn by turn)
SUB_TURNS = 4
class Repo:   # the tools' side, from the set's snapshot: the same question has the same answer in every run
    def __init__(self, files):
        self.files, self.cap = files, CAP

    @staticmethod
    def cut(lines, note="", cap=CAP):
        out, n = [], 0
        for l in lines:
            if out and n + len(l) > cap: break
            out.append(l[:cap])
            n += len(l) + 1
        return "\n".join(out) + (note.format(n=len(out)) if len(out) < len(lines) else "")

    def missing(self, path):
        near = sorted(self.files, key=lambda f: (Path(f).name != Path(path).name, Path(f).parent != Path(path).parent, f))[:8]
        return f"No such file: {path}. There are: " + ", ".join(near)

    def read(self, a):
        path = str(a.get("path", "")).lstrip("./")
        if path not in self.files: return self.missing(path)
        lines, at = self.files[path].splitlines(), max(1, int(a.get("offset") or 1))
        want = lines[at - 1:at - 1 + int(a["limit"])] if a.get("limit") else lines[at - 1:]
        if not want: return f"{path} has {len(lines)} lines."
        body = self.cut(want, cap=self.cap)
        n = body.count("\n") + 1
        return body + (f"\n[lines {at} to {at + n - 1} of {len(lines)}]" if at - 1 + n < len(lines) else "")

    def search(self, a):
        pat, path = str(a.get("pattern", "")), str(a.get("path") or "").strip("./")
        try: find = regex.compile(pat).search if regex else re.compile(pat).search
        except Exception as e: return f"bad expression: {e}"
        hits, t0 = [], time.monotonic()
        for f, text in self.files.items():
            if path and not f.startswith(path): continue
            if len(hits) >= 5000 or time.monotonic() - t0 > 5: break   # (0.4 s until 24 Dec 13:00: the answer then hung on how busy the box was, at 6 of 483 turns with six agents)
            for i, l in enumerate(text.splitlines(), 1):
                try:
                    if find(l, **(dict(timeout=0.05) if regex else {})): hits.append(f"{f}:{i}: {l.strip()[:160]}")
                except TimeoutError: return "the expression takes too long"
        return self.cut(hits, f"\n[{{n}} of {len(hits)} matches]", self.cap) if hits else "no match"

    def list(self, a):
        path = str(a.get("path") or "").strip("./")
        names = sorted({f[len(path) + 1 if path else 0:].split("/")[0] + ("/" if "/" in f[len(path) + 1 if path else 0:] else "")
                        for f in self.files if not path or f.startswith(path + "/")})
        return self.cut(names, f"\n[{{n}} of {len(names)}]", self.cap) if names else f"No such directory: {path}"

    def edit(self, a):
        path, old = str(a.get("path", "")).lstrip("./"), str(a.get("old", ""))
        if path not in self.files: return self.missing(path)
        k = self.files[path].count(old) if old else 0
        if k != 1: return f"not done: the old text occurs {k} times in {path}"
        self.files = {**self.files, path: self.files[path].replace(old, str(a.get("new", "")))}
        return f"{path}: replaced once"

    def answer(self, name, arguments, cap=CAP):
        self.cap = cap
        try: a = json.loads(arguments or "{}")
        except ValueError: return "the arguments are not JSON"
        try:
            if name == "read_file": return self.read(a)
            if name == "search": return self.search(a)
            if name == "list_dir": return self.list(a)
            if name == "edit_file": return self.edit(a)
            if name == "run": return "Commands are turned off in this session. Use read_file, search, list_dir and edit_file."
        except (TypeError, ValueError, AttributeError) as e: return f"bad arguments: {e}"
        return f"No such tool: {name}"


class Client:
    def __init__(self, a):
        u = urllib.parse.urlparse(a.url)
        self.host, self.port, self.key, self.args, self.lock = u.hostname, u.port or 80, os.environ.get("API_KEY"), a, threading.Lock()
        self.model = a.model or self.get("/v1/models")["data"][0]["id"]
        self.out = open(Path(a.out) / f"{a.label}.turns.jsonl", "a")
        self.said = open(Path(a.out) / f"{a.label}.said.jsonl", "a")

    def headers(self):
        return {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}

    def get(self, path):
        c = http.client.HTTPConnection(self.host, self.port, timeout=20)
        c.request("GET", path, headers=self.headers())
        out = json.loads(c.getresponse().read())
        c.close()
        return out

    def ask(self, who, messages, tools, seed, phase, most=None):
        """One request to its end -> (row, the assistant's message, its calls)."""
        a = self.args
        body = dict(model=self.model, messages=messages, tools=tools, max_tokens=most or a.most, temperature=a.temp, top_p=a.top_p, seed=seed, stream=True,
                    stream_options=dict(include_usage=True), reasoning_effort=a.think)
        if a.think == "none": body["chat_template_kwargs"] = dict(enable_thinking=False)
        row = dict(label=a.label, phase=phase, who=who, seed=seed)
        t, seen, said, thought, calls, usage, fin, timings = [], None, [], [], {}, {}, None, {}
        conn, sent = http.client.HTTPConnection(self.host, self.port, timeout=a.limit), time.monotonic()
        row["at"] = time.time()
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), self.headers())
            r = conn.getresponse()
            if r.status != 200: raise RuntimeError(f"HTTP {r.status}: {r.read(400)!r}")
            while line := r.readline():
                now = time.monotonic()
                if line.strip() == b"data: [DONE]": row["ended"] = True; continue   # (the server's own last word: the reply is whole)
                if not line.startswith(b"data:"): continue
                f = json.loads(line[5:])
                if "error" in f: raise RuntimeError(str(f["error"])[:400])
                usage, timings = f.get("usage") or usage, f.get("timings") or timings
                for c in f.get("choices") or []:
                    d, fin = c.get("delta") or {}, c.get("finish_reason") or fin
                    if d.get("reasoning_content"): thought.append(d["reasoning_content"])
                    if d.get("content"): said.append(d["content"])
                    for x in d.get("tool_calls") or []:
                        call = calls.setdefault(x.get("index", 0), dict(id="", type="function", function=dict(name="", arguments="")))
                        call["id"] = x.get("id") or call["id"]
                        for k in ("name", "arguments"): call["function"][k] += (x.get("function") or {}).get(k) or ""
                    if d.get("content") or d.get("tool_calls"): seen = seen or now
                    if d.get("reasoning_content") or d.get("content") or d.get("tool_calls"): t.append(now)
            row["done"] = time.monotonic()   # (before anything is written down)
            if not usage or not t: raise RuntimeError(f"no {'usage' if t else 'reply'} (finish {fin})")
        except Exception as e:
            row["error"] = repr(e)[:500]
        finally:
            conn.close()
        calls = [calls[i] for i in sorted(calls)]
        if "error" not in row:
            n, gaps = usage["completion_tokens"], [y - x for x, y in zip(t, t[1:])]
            row.update(prompt=usage["prompt_tokens"], cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0), n=n, finish=fin, sent=sent,
                       first=t[0] - sent, seen=seen - sent if seen else None, turn=t[-1] - sent, speed=(n - 1) / (t[-1] - t[0]) if n > 8 and t[-1] > t[0] else None,
                       pause=max(gaps, default=0.0), pauses=sum(g > 0.5 for g in gaps), stood=[[round(row["at"] + x - sent, 2), round(g, 2)] for x, g in zip(t, gaps) if g > 0.5], last=t[-1], bursts=1 + sum(g > 0.008 for g in gaps),   # (what one window of the engine wrote arrives at once)
                        call=[self.right(c, tools) for c in calls], thought=len("".join(thought)),
                       **{k: timings.get(k) for k in ("prompt_ms", "predicted_ms", "draft_n", "draft_n_accepted")})
            row["new"] = row["prompt"] - row["cached"]
        with self.lock:
            self.out.write(json.dumps(row) + "\n"), self.out.flush()
            self.said.write(json.dumps(dict(phase=phase, who=who, seed=seed, thought="".join(thought), said="".join(said), calls=calls)) + "\n"), self.said.flush()
        reply = dict(role="assistant", content="".join(said) or None)
        if thought: reply["reasoning_content"] = "".join(thought)
        if calls and fin == "tool_calls": reply["tool_calls"] = calls
        elif not said: reply["content"] = "(cut off)"
        return row, reply, calls if fin == "tool_calls" else []

    @staticmethod
    def right(call, tools):   # a call to a tool there is, with JSON arguments that have what it needs and nothing it does not know
        spec = next((t["function"]["parameters"] for t in tools if t["function"]["name"] == call["function"]["name"]), None)
        try: a = json.loads(call["function"]["arguments"])
        except ValueError: return False
        return bool(spec) and isinstance(a, dict) and set(spec["required"]) <= set(a) <= set(spec["properties"])


class Session:
    def __init__(self, client, name, d, repo, seed):
        self.c, self.name, self.messages, self.tools, self.repo, self.seed, self.at = client, name, list(d["messages"]), d["tools"], Repo(repo.files), seed, 0
        self.caps = d.get("caps") or [CAP]

    def turn(self, phase, most=None):
        row, reply, calls = self.c.ask(self.name, self.messages, self.tools, self.seed * 1000 + self.at, phase, most)
        cap = self.caps[self.at % len(self.caps)]
        self.at += 1
        if "error" in row: return row
        self.messages.append(reply)
        for c in calls: self.messages.append(dict(role="tool", tool_call_id=c["id"], content=self.repo.answer(c["function"]["name"], c["function"]["arguments"], cap)))
        if not calls:   # said it is done, or was cut off: the user has it go on
            self.messages.append(dict(role="user", content="Go on: take the next file or question that is still open, one short step at a time." if row["finish"] == "stop"
                                      else "Your reply was cut off. Go on with one short step."))
        if getattr(self.c.args, "even", False):   # (soak.py has none)
            k = (self.at + 7 * self.seed) % len(EVEN)
            for i, m in enumerate(self.messages[-max(1, len(calls)):]): m["content"] = self.even(m["content"], (LARGE.get(k) if self.c.args.large else None) or EVEN[k] if i == 0 else 0)
        return row

    def even(self, text, size):   # cut to so many characters, or gone on with pieces of other files until there are so many
        text, names, k = self.repo.cut(text.splitlines(), cap=max(100, size)) if text else "", sorted(self.repo.files), 31 * self.seed + 17 * self.at
        while size - len(text) > 60:
            f, k = names[k % len(names)], k + 1
            text += f"\n\nBeside it, {f}:\n" + self.repo.files[f][:max(0, size - len(text) - len(f) - 14)]
        return text


def moved_on(d):   # another conversation of the same length: the same exchanges, a thought and call with its answer each, from another place on
    head, rest = d["messages"][:2], d["messages"][2:]
    pairs = [rest[i:i + 2] for i in range(0, len(rest), 2)]
    k = len(pairs) // 3
    return dict(d, messages=head + [m for p in pairs[k:] + pairs[:k] for m in p])


def both(rows, who):
    """From when to when every one of `who` was at it, and the rows of each: None if they never were."""
    mine = {w: [r for r in rows if r["who"] == w] for w in who}
    if not mine or not all(mine.values()): return None
    begin, end = max(min(r["sent"] for r in m) for m in mine.values()), min(max(r["last"] for r in m) for m in mine.values())
    return (begin, end, mine) if end > begin else None


def together(rows, who):
    """Tokens a second each of `who` wrote while every one of them was at it: a turn that goes past the first to end counts by its share."""
    if not (x := both(rows, who)): return None
    begin, end, mine = x
    return {w: sum(r["n"] * max(0.0, min(end, r["last"]) - max(begin, r["sent"])) / (r["last"] - r["sent"]) for r in m) / (end - begin) for w, m in mine.items()}


def turn100(rows):   # seconds of a turn of 100 tokens at the medians
    first, speed = [r["first"] for r in rows], [r["speed"] for r in rows if r.get("speed")]
    return st.median(first) + 99 / st.median(speed) if speed else None


def tier(text, stages):
    """The engine's lines of a phase: what the cards of each stage waited for the CPU's experts, bulk reads, graph captures, moved experts."""
    wait, k = [0.0] * len(stages), 0
    for l in re.findall(r"ds41 cpu tier (.*)", text):
        k += 1
        for layer, ms in re.findall(r"\bL(\d+) hit=\S+ cpu_exposed_ms=([\d.]+)", l):
            s = next((i for i, (lo, hi) in enumerate(stages) if lo <= int(layer) < hi), None)
            if s is not None: wait[s] += float(ms)
    bulk = [(int(n), float(ms)) for n, ms in re.findall(r"ds41 bulk: (\d+) rows at \d+ in \d+ chunks?, ([\d.]+) ms", text)]
    cap = [float(x) for x in re.findall(r"graph captures so far .*?, ([\d.]+) ms", text)]
    decode = [float(x) for x in re.findall(r"slot \d+ done: \d+ tokens in ([\d.]+) ms", text)]
    return dict(replies=k, decode_ms=sum(decode), wait_ms=[round(x) for x in wait], bulk_rows=sum(n for n, _ in bulk), bulk_ms=sum(ms for _, ms in bulk),
                capture_ms=cap[-1] - cap[0] if len(cap) > 1 else 0.0)


EVEN = 0, 330, 0, 1900, 450, 0, 3400, 0, 420, 1700, 0, 2450, 500, 0, 4700, 300, 0, 2050, 750, 1500   # --even: characters a turn has to read, in turn: spread as in the first arms on eight cards, 300 tokens on the mean
LARGE = {6: 17500, 11: 42000}   # --large: two of the twenty have about 5,000 and 12,000 tokens instead
MANY = dict(four=4, five=5, six=6)   # phases of as many long sessions at once


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phases", nargs="*")
    ap.add_argument("--url", default=os.environ.get("SERVER_URL", "http://127.0.0.1:8097"))
    ap.add_argument("--set", default="/bench/agent")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--label", default="std")
    ap.add_argument("--model")
    ap.add_argument("--think", default="high", help="none, low, high, max: as the client asks for it")
    ap.add_argument("--turns", type=int, default=12, help="of an agent alone; where several work, of the first to end twice as many")
    ap.add_argument("--secs", type=float, help="four, five, six: everybody goes on this long, instead of --turns")
    ap.add_argument("--timed", action="store_true", help="two and three go on for --secs as well: a fast model had its turns done in 43 s, too short to judge it by")
    ap.add_argument("--even", action="store_true", help="what a turn adds to read is as long in every run, whatever the model asked for (EVEN, or the set's own lengths.json: characters)")
    ap.add_argument("--large", action="store_true", help="with --even: one answer in ten is long, 5,000 or 12,000 tokens (LARGE)")
    ap.add_argument("--every", type=float, default=4.0, help="returns1, returns2: seconds from one of a's requests to its next, if the one before is through")
    ap.add_argument("--returns", type=int, default=15, help="returns1, returns2: how many of them")
    ap.add_argument("--most", type=int, default=1000, help="tokens a reply may have")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--limit", type=float, default=600, help="seconds without a byte before a request counts as lost")
    ap.add_argument("--engine-log", default=os.environ.get("SERVER_LOG"))
    a = ap.parse_args()
    folder, out = Path(a.set), Path(a.out)
    global EVEN
    if (own := folder / "lengths.json").exists(): EVEN = tuple(json.loads(own.read_text()))   # a set's own lengths for --even (round two's second set: those of a real session)
    every = ["open-a", "one-a", "open-b", "one-b", "two", "beside", "one-c", "three", "fan3", "fan5"]
    phases = a.phases or every
    if bad := [p for p in phases if p not in every + ["open-c", "open-d", "open-e", "open-f", *MANY, "returns1", "returns2"]]: sys.exit(f"no such phase: {bad}")
    c, repo = Client(a), Repo(json.loads((folder / "repo.json").read_text()))
    needs_fan = any(p.startswith("fan") for p in phases)
    needs_returns = any(p.startswith("returns") for p in phases)
    subs = json.loads((folder / "subs.json").read_text()) if needs_fan else []
    prompts = json.loads((folder / "prompts.json").read_text()) if needs_fan or needs_returns else {}
    for key in (("close",) if needs_fan else ()) + (("note", "more") if needs_returns else ()):
        if not isinstance(prompts.get(key), str) or not prompts[key].strip():
            sys.exit(f"prompts.json needs a nonempty {key} prompt")
    s = {n: Session(c, n, json.loads((folder / f"{n}.json").read_text()), repo, i + 1) for i, n in enumerate("abc")}
    if any(p in ("open-d", "open-e", "open-f", *MANY) for p in phases):
        s.update({n: Session(c, n, moved_on(json.loads((folder / f"{of}.json").read_text())), repo, i + 4) for i, (n, of) in enumerate(zip("def", "abc"))})
    alone = {}   # session: (tokens a second, seconds of a turn of 100) with nobody beside it
    stages = [tuple(map(int, x.split(":")[1].split("-"))) for x in os.environ.get("FNX_STAGES", "").split(",") if ":" in x]
    log = Path(a.engine_log) if a.engine_log else None
    failed, yielded = 0, False

    def play(phase, plan, until=None, secs=None):   # plan: {session: turns}; until: an event that ends the others' turns; secs: turns begin until then, however many
        rows, lock, ended = [], threading.Lock(), threading.Event()   # (ended: one is through; what the others do from there on tells nothing)
        end = time.monotonic() + secs if secs else None

        def go(name, n):
            k = 0
            while (time.monotonic() < end and not ended.is_set() if end else k < n and not ended.is_set() if until is None or name == "c" else not until.is_set() or k < 2):
                r = s[name].turn(phase)
                with lock: rows.append(r)
                k += 1
                if "error" in r: break
            if until is None: ended.set()
            elif name == "c": until.set()   # whatever came of it: the others go on until then
        ts = [threading.Thread(target=go, args=x) for x in plan.items()]
        for x in ts: x.start()
        for x in ts: x.join()
        return rows

    def returns(phase, writers):
        mine, theirs, lock, done, caps = [], [], threading.Lock(), threading.Event(), s["a"].caps

        def write(w):
            x, k = s[w], 0
            while not done.is_set():
                last, say = x.messages[-1], prompts["more" if k else "note"]
                if last["role"] == "tool": x.messages[-1] = dict(last, content=last["content"] + "\n\n" + say)
                elif last["role"] == "user": x.messages[-1] = dict(role="user", content=say)
                else: x.messages.append(dict(role="user", content=say))
                r = x.turn(phase, 2 * a.most)
                with lock: theirs.append(r)
                k += 1
                if "error" in r: break

        def read():
            t0 = time.monotonic()
            for k in range(a.returns):
                time.sleep(max(0.0, t0 + 3 + k * a.every - time.monotonic()))   # (3: the writers have begun)
                r = s["a"].turn(phase)
                mine.append(r)
                if "error" in r: break
            done.set()
        s["a"].caps = [CAP]
        ts = [threading.Thread(target=write, args=(w,)) for w in writers] + [threading.Thread(target=read)]
        for x in ts: x.start()
        for x in ts: x.join()
        s["a"].caps = caps
        ok = [r for r in theirs if "error" not in r]
        return mine + [r for r in theirs if "error" in r], dict(writers=len(writers), w_speed=st.median(x) if (x := [r["speed"] for r in ok if r.get("speed")]) else None, w_pause=max((r["pause"] for r in ok), default=None),
                                                                 w_pauses=sum(r["pauses"] for r in ok), w_tokens=sum(r["n"] for r in ok))

    def fan(phase, k):
        rows, lock, reports = [], threading.Lock(), [None] * k
        system = s["a"].messages[0]

        def sub(i):
            x = Session(c, f"s{i}", dict(messages=[system, dict(role="user", content=subs[i])], tools=s["a"].tools), repo, 100 + 10 * k + i)
            for j in range(SUB_TURNS):
                last = j == SUB_TURNS - 1
                close = prompts["close"] if last else ""
                if last and x.messages[-1]["role"] == "tool": x.messages[-1] = dict(x.messages[-1], content=x.messages[-1]["content"] + "\n\n" + close)
                elif last: x.messages.append(dict(role="user", content=close))
                r = x.turn(phase)
                with lock: rows.append(r)
                if "error" in r: return
            reports[i] = next((m.get("content") for m in reversed(x.messages) if m["role"] == "assistant"), "") or ""
        t0 = time.monotonic()
        ts = [threading.Thread(target=sub, args=(i,)) for i in range(k)]
        for x in ts: x.start()
        for x in ts: x.join()
        took = time.monotonic() - t0
        s["a"].messages.append(dict(role="user", content="\n\n".join(f"Sub-agent {i + 1} reports: {str(x)[:900]}" for i, x in enumerate(reports))))
        back = s["a"].turn(phase)
        return rows + [back], dict(fan=k, fan_s=took, fan_rate=sum(r.get("n", 0) for r in rows) / took, back_first=back.get("first"), back_new=back.get("new"))

    for p in phases:
        if (out / "yield").exists():   # somebody waits for the cards
            yielded = True
            break
        t0, mark, at, extra = time.monotonic(), log.stat().st_size if log and log.exists() else 0, time.time(), {}
        if p.startswith("open"): rows = play(p, {p[-1]: 1})
        elif p.startswith("one"): rows = play(p, {p[-1]: a.turns})
        elif p == "two": rows = play(p, {"a": 2 * a.turns, "b": 2 * a.turns}, secs=a.secs if a.timed else None)
        elif p == "beside": rows = play(p, {"a": 0, "b": 0, "c": 1}, threading.Event())
        elif p == "three": rows = play(p, {"a": 2 * a.turns, "b": 2 * a.turns, "c": 2 * a.turns}, secs=a.secs if a.timed else None)
        elif p in MANY: rows = play(p, {w: a.turns for w in "abcdef"[:MANY[p]]}, secs=a.secs)
        elif p.startswith("returns"): rows, extra = returns(p, "bc"[:int(p[7:])])
        else: rows, extra = fan(p, int(p[3:]))
        ok, bad = [r for r in rows if "error" not in r], [r for r in rows if "error" in r]
        failed += len(bad)
        long_, short = [r for r in ok if r["new"] >= 4000], [r for r in ok if r["new"] < 4000]
        med = lambda k, v=short: st.median(x) if (x := [r[k] for r in v if r.get(k) is not None]) else None
        m = dict(label=a.label, phase=p, at=at, secs=time.monotonic() - t0, requests=len(rows), errors=len(bad), new=med("new"), prompt=med("prompt"), first=med("first"),
                 first_p90=sorted(r["first"] for r in short)[int(0.9 * (len(short) - 1))] if short else None, seen=med("seen"), read_ms=med("prompt_ms"),
                 n=med("n"), speed=med("speed"), turn=med("turn"), pause=max((r["pause"] for r in ok), default=None), pauses=sum(r["pauses"] for r in ok),
                 pause_med=med("pause"), wrote=sum(r["n"] for r in ok),
                 kept=sum(r["draft_n_accepted"] or 0 for r in ok) / d if (d := sum(r["draft_n"] or 0 for r in ok)) else None, calls=sum(len(r["call"]) for r in ok),
                 calls_right=sum(sum(r["call"]) for r in ok), cut=sum(r["finish"] == "length" for r in ok), **extra)
        late = lambda k: sorted(r[k] for r in short)[min(len(short) - 1, int(0.95 * len(short)))] if short else None
        m.update(first_p95=late("first"), turn_p95=late("turn"))
        who = sorted({r["who"] for r in short})
        # (a turn's own figures from the turns that lay for the most part in the time all were at it: the last to end has the cards to itself)
        x = both(short, who)
        inside = [r for r in short if x and min(x[1], r["last"]) - max(x[0], r["sent"]) > (r["last"] - r["sent"]) / 2]
        each, t100 = together(short, who) or {}, {w: turn100([r for r in inside if r["who"] == w]) for w in who}
        m.update(turns_h=3600 * sum(x[0] < r["last"] <= x[1] for r in short) / (x[1] - x[0]) if x else None)
        m.update(together=sum(each.values()) or None, turn100=turn100(inside) if inside else None, by={w: dict(together=each.get(w), turn100=t100[w]) for w in who})
        if p.startswith("one") and each: alone[p[-1]] = each[p[-1]], t100[p[-1]]
        if p in ("two", "beside", "three") and each and all(w in alone and t100[w] for w in who):
            m.update(work=sum(each[w] / alone[w][0] for w in who), work100=sum(alone[w][1] / t100[w] for w in who))
        m["long"] = [dict(who=r["who"], new=r["new"], first=r["first"], rate=r["new"] / r["prompt_ms"] * 1e3 if r.get("prompt_ms") else None) for r in long_]
        if log and log.exists():
            with open(log, errors="replace") as f:
                f.seek(mark)
                m["tier"] = tier(f.read(), stages)
        with open(out / f"{a.label}.phases.jsonl", "a") as f: f.write(json.dumps(m) + "\n")
        num = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
        line = f"{a.label} {p}: {len(ok)} of {len(rows)} requests"
        if long_: line += "; read " + ", ".join(f"{r['who']} {r['new']} in {r['first']:.1f} s ({num(r['rate'], 0)} a second)" for r in m["long"])
        if short:
            line += (f"; {len(short)} short turns, medians: {num(m['new'], 0)} new, first {num(m['first'])} s (p90 {num(m['first_p90'])}), seen {num(m['seen'])}, {num(m['n'], 0)} written at "
                     f"{num(m['speed'], 1)} tok/s, turn {num(m['turn'])} s, of 100 tokens {num(m.get('turn100'))}")
        line += f"; total {num(m['together'], 1)} tok/s, reads included" + (f", work {m['work']:.2f} by tokens, {m['work100']:.2f} by turns" if "work" in m else "") + f"; longest pause {num(m['pause'])} s, {m['pauses']} over half a second; calls right {m['calls_right']} of {m['calls']}, cut off {m['cut']}"
        line += f"; 19 in 20 first words within {num(m['first_p95'])} s, turns within {num(m['turn_p95'])} s; {num(m['turns_h'], 0)} turns an hour"
        if "writers" in extra: line += f"; beside {extra['writers']} writing at {num(extra['w_speed'], 1)} tok/s each, longest gap {num(extra['w_pause'])} s, {extra['w_pauses']} over half a second"
        if "fan" in extra: line += f"; {extra['fan']} sub-agents done in {extra['fan_s']:.1f} s, {extra['fan_rate']:.1f} tok/s of all, reads included, then a's first word {num(extra['back_first'])} s"
        if bad: line += f"; FIRST ERROR {bad[0]['who']} {bad[0]['error'][:200]}"
        print(line, flush=True)
        with open(out / "summary.txt", "a") as f: f.write(line + "\n")
        if bad and (p.startswith("open") or any("engine" in r["error"] for r in bad)): break   # nothing to go on from; the front end starts a dead one again, for nobody
    if yielded: print(f"{a.label}: gave the cards up before {p}", flush=True)
    sys.exit(3 if failed else 0)


if __name__ == "__main__":
    main()
