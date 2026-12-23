#!/usr/bin/env python3
"""A Polyglot run in tidy tables (docs/ds41-bench.md says what each field is):

    polyglot_metrics.py RUN POLYDIR OUTDIR PART...      PART: hold.sh's folders of the run, with poly_record.py's rec/ in them, in order

OUTDIR/RUN.requests.jsonl, RUN.exercises.jsonl, RUN.intervals.jsonl: a line a request to the server, an exercise, and a stretch of the engine's own busy log.
Numbers and names only, no text of a prompt or an answer. It needs the front end's tokenizer (front/vendor, TOKENIZER=data/tokenizer-...), so it runs where the
server's image is: serve/ds41/polyglot_metrics.sh. A field nothing was measured for is null."""
import bisect, json, os, re, statistics as st, sys, time
from collections import defaultdict
from pathlib import Path

from polyglot_tests import tries
root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root / "front/vendor"))
run, P, dest, parts = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), [Path(p) for p in sys.argv[4:]]
rows = lambda f: [json.loads(l) for l in open(f, errors="replace") if l.strip()] if Path(f).exists() else []
text = lambda f: Path(f).read_text(errors="replace") if Path(f).exists() else ""
r1 = lambda x, n=1: None if x is None else round(x, n)


def tokenizer(d):
    import strata_tokenizer as ST
    vocab = json.loads((d / "vocab.json").read_text())
    names = [None] * len(vocab)
    for k, i in vocab.items(): names[i] = k
    return ST.Tokenizer(names, (d / "merges.txt").read_text().split("\n"), json.loads((d / "token_type.json").read_text()), pre=json.loads((d / "tokenizer.json").read_text())["pre"])


tok = tokenizer(Path(os.environ.get("TOKENIZER", root / "data/tokenizer-ds41")))
memo = {}


def count(s):
    if s not in memo: memo[s] = len(tok.encode(s)) if s else 0
    return memo[s]


# --- the exercises: every attempt at one, in this run and in others of the same folder (a client can have been switched while the server ran on), and what is in its folder
done, order = {r["ex"]: r for r in rows(P / f"{run}.done.jsonl")}, [l.strip() for l in open(P / "order.txt") if l.strip()]
clients = sorted(json.loads(text(f))["client_since"] for p in parts for f in (p / "rec").glob("settings*.json"))   # when a client began: whatever the one before had open ended there
attempts = []
for f in P.glob("*.begun.jsonl"):
    name = f.name[:-len(".begun.jsonl")]
    fin, mine = {r["ex"]: r["at"] for r in rows(P / f"{name}.done.jsonl")}, rows(f)
    for i, b in enumerate(mine):
        again = next((x["at"] for x in mine[i + 1:] if x["ex"] == b["ex"]), None)
        last = again is None and b["ex"] in fin
        attempts.append(dict(run=name, ex=b["ex"], a=b["at"], b=fin[b["ex"]] if last else min([c for c in clients if c > b["at"]] + [again or time.time()]), last=last))
span = {x["ex"]: (x["a"], x["b"]) for x in attempts if x["run"] == run and (x["last"] or x["ex"] not in done)}


def folder(ex, of=run): return P / of / ex.split("/")[0] / "exercises/practice" / ex.split("/")[1]


def words(ex, of):   # what only its requests say: runs of six words of its instructions and of its files
    d, w = folder(ex, of), []
    for f in [*d.glob(".docs/*.md"), *(p for p in d.rglob("*") if p.is_file() and p.suffix in (".py", ".rs", ".go", ".js", ".java", ".cpp", ".h") and p.stat().st_size < 60000 and "node_modules" not in p.parts)]:
        x = re.findall(r"\w+", text(f)); w += [" ".join(x[i:i + 6]) for i in range(0, len(x) - 6, 3)]
    return set(w)


own = {(x["run"], x["ex"]): None for x in attempts}


def edited(ex, of):   # the names of the files aider lets the model edit, as its first message lists them
    f = json.loads(text(folder(ex, of) / ".meta/config.json") or "{}").get("files", {})
    return {Path(x).name for x in f.get("solution", []) if x not in ("CMakeLists.txt", "Cargo.toml", *f.get("test", []), *f.get("example", []))}


def whose(at, body):   # the attempt a request belongs to: by its time, then the files it names (one exercise is there in several languages, with the same text), then its words
    open_ = [x for x in attempts if x["a"] - 1 <= at <= x["b"] + 1]
    if m := re.search(r"modify the supplied files: ([^\\\n]+)", body): open_ = [o for o in open_ if edited(o["ex"], o["run"]) == set(m[1].split())] or open_
    if len(open_) < 2: return open_[0] if open_ else None
    x = re.findall(r"\w+", body); said = {" ".join(x[i:i + 6]) for i in range(len(x) - 6)}
    for o in open_:
        if own[k := (o["run"], o["ex"])] is None: own[k] = words(o["ex"], o["run"])
    score = [len(own[o["run"], o["ex"]] & said) for o in open_]
    return open_[score.index(max(score))] if max(score) else None


def kind(messages):   # what Aider asks for
    first, last = str(messages[0].get("content")), str(messages[-1].get("content"))
    if "summarize this partial conversation" in first: return "summary"      # its own history, when that gets long
    if "Fix any errors below, if possible" in last: return "lint"             # what its lint step reports
    if "failed to match" in last or "SEARCH/REPLACE block" in last and "# Fix" in last or "did not conform" in last: return "edit"
    if "See the testing errors above" in last: return "tests"                 # the second try
    return "first"


def asked(ex):   # what Aider asked for, in order, by its own history: for the requests whose text the server kept only the beginning of
    e = ["first"]
    for m in re.finditer(r"^> # Fix (any errors) below|^#### See the (testing) errors above|^> #.*SEARCH/REPLACE blocks? (failed)|^> Only \d+ (reflections) allowed", text(folder(ex) / ".aider.chat.history.md"), re.M):
        if m[4]: e.pop()   # that one was not sent
        else: e.append("lint" if m[1] else "tests" if m[2] else "edit")
    return e


def pieces(log):
    """A stream that is left alone goes on by itself on the engine's solo path, and back into a slot when company comes: each time stopped and begun anew where it was, with its draft count.
    The server's record has only the last piece's; the engine's log has them all. Chains of pieces, first ones first."""
    found, open_ = [], {}
    for l in log.splitlines():
        if m := re.match(r"sfnx: slot (\d+) \(lane \d+\) admitted: prompt (\d+) = (\d+) reused \+ (\d+) read in (\d+) ms", l): open_[m[1]] = dict(p=int(m[2]), read=int(m[4]), solo=False)
        elif m := re.match(r"sfnx: slot (\d+) done: (\d+) tokens in (\d+) ms \((\w+)\)(?:.*?drafts (\d+) of (\d+))?", l):
            if x := open_.pop(m[1], None): found.append(dict(x, n=int(m[2]), ms=int(m[3]), how=m[4], kept=int(m[5] or 0), drafts=int(m[6] or 0), lookup=0))
        elif m := re.match(r"sfnx: slot \d+: prompt (\d+) tokens = \d+ reused \+ (\d+) read in \d+ ms, (\d+) generated in (\d+) ms \([\d.]+ tok/s\), drafts (\d+) of (\d+), (\d+) rounds \((\d+) with lookup", l):
            found.append(dict(p=int(m[1]), read=int(m[2]), solo=True, n=int(m[3]), ms=int(m[4]), how="", kept=int(m[5]), drafts=int(m[6]), lookup=int(m[8]), rounds=int(m[7])))
    chains = []
    for x in found:
        more = lambda c: x["p"] - c[-1]["p"] - c[-1]["n"]   # (where the server ends the thinking it adds a sentence of its own, and that is read)
        c = next((c for c in reversed(chains) if -2 <= more(c) <= 120 and x["read"] <= max(0, more(c)) + 3), None)
        c.append(x) if c else chains.append([x])
    return chains


# --- the engine's log and the front end's, part by part
requests, intervals = [], []
for part in parts:
    rec = part / "rec"
    texts, off = {r["id"]: r for r in rows(rec / "texts.jsonl")}, json.loads(text(rec / "clock.json") or "{}").get("wall_minus_monotonic", 1797474935.6414)
    live, progress = defaultdict(list), defaultdict(list)
    for l in rows(rec / "live.jsonl"):
        for s in l.get("slots") or []: live[s[2]].append((l["t"], s[1], s[7] or 0))
    since = min((v[0][0] for v in live.values()), default=float("inf"))   # what began before that has only the server's log, in whole seconds
    log = "\n".join(text(f) for f in sorted(part.glob("*.engine.log")))
    chains = pieces(log)
    # the server's running count, for requests from before the recorder: a request's tokens and seconds only grow, and by little from line to line
    track = []
    for l in "\n".join(text(f) for f in sorted(part.glob("*.server.log"))).splitlines():
        if m := re.match(r"\[sfnx\] (?:thinking|answering): (\d+) of .*?, [\d.]+ tok/s, (\d+) s", l):
            n, s = int(m[1]), int(m[2])
            near = min((t for t in track if t[-1][0] <= n and 0 <= s - t[-1][1] <= 60), key=lambda t: (n - t[-1][0], s - t[-1][1]), default=None)
            if near and n - near[-1][0] <= 130 * (s - near[-1][1] + 1): near.append((n, s))
            else: track.append([(n, s)])
        elif m := re.match(r"\[sfnx\] done: (\d+) tokens in (\d+) s", l):
            t = min((t for t in track if t[-1][0] <= int(m[1])), key=lambda t: int(m[1]) - t[-1][0] + abs(int(m[2]) - t[-1][1]), default=None)
            if t: progress[int(m[1])].append(t); track.remove(t)
    for r in rows(rec / "requests.jsonl"):
        x, e = texts.get(r["id"]) or {}, r.get("engine") or {}
        try: body = json.loads(x.get("input") or "{}")
        except ValueError: body = {}   # (cut off at 65,536 characters)
        messages = body.get("messages") or []
        raw, at = x.get("input") or "", r["started_at"]
        it = whose(at + 1, raw) if raw else None
        if it is None or it["run"] != run or r["state"] == "disconnected" and not messages[1:]: continue   # not Aider's, or another run's
        ex = it["ex"]
        n, answer = e.get("output_tokens"), count(x.get("output") or "")
        thought = None if n is None else max(0, n - answer - (1 if x.get("reasoning") else 0))
        steps = [(t, g) for t, s, g in live.get(e.get("id")) or [] if s == "decoding"] if at > since else []
        pauses, last, slow = [], None, (progress.get(n) or [[]])[-1]   # (slow: from the server's log, in whole seconds)
        for t, g in steps:
            if last and g > last[1]: pauses.append(t - last[0])
            if not last or g > last[1]: last = (t, g)
        d = dict(run=run, part=part.name, id=r["id"], ex=ex, broken_off=not it["last"] and ex in done, kind=kind(messages) if messages else "summary" if "summarize this partial conversation" in raw[:4000] else None, start=round(at, 2), end=r1(r.get("finished_at"), 2), queue_s=r1(r.get("queue_s"), 2),
                 prompt=e.get("prompt_tokens"), held=e.get("reused"), read=None if e.get("prompt_tokens") is None else e["prompt_tokens"] - (e.get("reused") or 0), read_s=r1((e.get("prompt_ms") or 0) / 1000, 2),
                 first_word_s=r1(r.get("first_token_s"), 2), tokens=n, thinking=thought, answer=None if n is None else n - thought, thinking_cut=thought is not None and thought >= 24570,
                 drafts=e.get("drafts_offered"), kept=e.get("drafts_accepted"), decode_s=r1((e.get("decode_ms") or 0) / 1000, 2), tok_s=e.get("decode_tok_s"), finish=e.get("finish") or r["state"],
                 longest_pause_s=r1(max(pauses), 1) if len(pauses) > 2 else max((b[1] - a[1] for a, b in zip(slow, slow[1:])), default=None))
        d["write_s"] = None if d["end"] is None or d["first_word_s"] is None else r1(d["end"] - d["start"] - d["first_word_s"], 2)   # (decode_s: of its last piece only)
        done_thinking = next((t for t, g in steps if thought and g >= thought), None)
        by_log = next((s for k, s in slow if k >= thought), slow[-1][1]) if thought and slow else None
        spent = 0 if not thought else done_thinking - (at + (d["first_word_s"] or 0)) if done_thinking else None if by_log is None else by_log - (d["first_word_s"] or 0)
        d["thinking_s"] = None if spent is None or d["write_s"] is None else r1(min(max(0, spent), d["write_s"]))
        c = next((c for c in chains if c[0]["p"] == d["prompt"] and n is not None and abs(sum(x["n"] for x in c) - n) <= 2 * len(c) + (120 if n > 24000 else 0)), None)
        if c: chains.remove(c); d.update(drafts=sum(x["drafts"] for x in c), kept=sum(x["kept"] for x in c))
        d.update(pieces=c and len(c), windows=c and sum(x.get("rounds") or x["n"] - x["kept"] for x in c), alone_tokens=c and sum(x["n"] for x in c if x["solo"]), alone_windows=c and sum(x["rounds"] for x in c if x["solo"]),
                 alone_kept=c and sum(x["kept"] for x in c if x["solo"]), lookup_windows=c and sum(x["lookup"] for x in c), messages=len(messages), _m=[str(m.get("content")) for m in messages])
        requests.append(d)
    # stretches of the engine's own busy log, with what the cards showed meanwhile
    t0 = None
    if m := re.search(r"^(\d+):(\d+):(\d+) run ", text(part / "hold.log"), re.M):
        day = time.gmtime(part.stat().st_mtime); year, (mon, dd) = day.tm_year, (int(part.name[:2]), int(part.name[2:4]))
        import calendar
        t0 = calendar.timegm((year, mon, dd, int(m[1]), int(m[2]), int(m[3])))
    cards = defaultdict(list)
    for l in text(part / "gpu.csv").splitlines()[1:]:
        f = l.split(",")
        if len(f) == 7 and t0: cards[int(f[1])].append((t0 + int(f[0]), *map(float, f[2:])))
    host = [h for h in rows(rec / "host.jsonl") if "busy" in h]
    was = None

    def around(a, b):   # what the cards and the box showed from a to b
        seen = {}
        for i, c in cards.items():
            k = [bisect.bisect_left(c, (t,)) for t in (a, b)]; c = c[k[0]:k[1] + 1]
            if c: seen[i] = dict(hot=max(v[1] for v in c), watt=round(st.mean(v[2] for v in c)), used_pct=round(st.mean(v[3] for v in c)), mem_mib=round(max(v[4] for v in c)), mhz=round(st.mean(v[5] for v in c)))
        h = [x for x in host if a <= x["t"] <= b + 10]
        return dict(cards=[seen[i] for i in sorted(seen)], ram_available_mib=min((x["mem_mib"]["MemAvailable"] for x in h), default=None), cpu_busy={g: round(st.mean(x["busy"][g] for x in h), 3) for g in h[0]["busy"]} if h else None)
    if "sfnx busy " not in log and cards:   # an engine without a busy log: minutes
        a, b = min(c[0][0] for c in cards.values()), max(c[-1][0] for c in cards.values())
        intervals += [dict(run=run, part=part.name, start=t, end=t + 60, stage0=None, stage1=None, pool_busy_pct=None, windows=None, pass_ms=None, drains=None, cold_a_window=None, moves=None, **around(t, t + 60)) for t in range(int(a), int(b), 60)]
    for l in log.splitlines():
        if m := re.match(r"sfnx busy ([\d.]+) to ([\d.]+) s: stage 0 (.*?); stage 1 (.*?); cpu pool busy (\d+)% of (\d+) ms; windows (\d+), a pass ([\d.]+) and ([\d.]+) ms; (\d+) drains", l):
            a, b = float(m[1]) + off, float(m[2]) + off
            stage = lambda s: {k.replace("-", "_"): int(v) for k, v in re.findall(r"([\w-]+) (\d+)%", s)}
            intervals.append(dict(run=run, part=part.name, start=round(a, 1), end=round(b, 1), stage0=stage(m[3]), stage1=stage(m[4]), pool_busy_pct=int(m[5]), windows=int(m[7]), pass_ms=[float(m[8]), float(m[9])], drains=int(m[10]),
                                  cold_a_window=None, moves=None, **around(a, b)))
        elif m := re.match(r"ds41_hint_v1 mode=\d+ calls=(\d+) asked=(\d+)", l): now = dict(asked=int(m[2]))
        elif (m := re.match(r"ds41_adapt_v1 on=\d started=(\d+)", l)) and intervals:   # the counters so far, at a request's end: shared out over the stretches since the last one
            now["moves"] = int(m[1])
            if was is not None:
                some = [i for i in intervals[was["i"]:] if i["windows"]]
                w = sum(i["windows"] for i in some)
                for i in some: i["cold_a_window"], i["moves"] = round((now["asked"] - was["asked"]) / w, 1), round((now["moves"] - was["moves"]) * i["windows"] / w)
            was = dict(now, i=len(intervals))

lo, hi = min((a for a, b in span.values()), default=0), max((b for a, b in span.values()), default=0)
intervals = [i for i in intervals if i["end"] > lo and i["start"] < hi]   # (two runs can share a load: qwen-high, then qwen-medium)

# --- what needs the others: the try, what was read again, who else was at work
requests.sort(key=lambda r: r["start"])
by = defaultdict(list)
for r in requests:
    if not r["broken_off"]: by[r["ex"]].append(r)   # (an attempt that was broken off is not the exercise's)
for ex, rs in by.items():
    second, before, mine, sent = False, [], [r for r in rs if r["kind"] != "summary"], asked(ex)
    if any(r["kind"] is None for r in mine) and len(mine) <= len(sent):   # (an open exercise's history can be ahead by one)
        for r, k in zip(mine, sent): r["kind"] = r["kind"] or k
    for r in mine[1:]:
        if r["kind"] == "first": r["kind"] = "edit"   # (a file name it could not read, and the like)
    for r in rs:
        second = second or r["kind"] == "tests"
        r["try"] = 2 if second else 1
        shared = 0
        for b in before:   # the leading messages both have, in tokens, and as far into the first that differs as they agree
            k = 0
            for x, y in zip(b, r["_m"]):
                if x == y: k += count(x) + 4; continue
                k += count(os.path.commonprefix([x, y])); break
            shared = max(shared, k)
        r["read_again"] = None if r["read"] is None or not r["_m"] else max(0, min(r["read"], shared - (r["held"] or 0)))
        before.append(r["_m"])
for r in requests:
    a, b = r["start"] + (r["first_word_s"] or 0), r["end"] or r["start"]
    lap = lambda x, y: max(0, min(b, y) - max(a, x))
    others = [o for o in requests if o is not r and o["end"] and o["start"] < b and o["end"] > a]
    r["beside_writer_s"] = r1(sum(lap(o["start"] + (o["first_word_s"] or 0), o["end"]) for o in others))
    r["beside_read_s"] = r1(sum(lap(o["start"] + (o["queue_s"] or 0), o["start"] + (o["first_word_s"] or 0)) for o in others))
    del r["_m"]

tests = defaultdict(list)
for t in rows(P / f"{run}.tests.jsonl"): tests[t["ex"]].append(t)
exercises = []
for i, ex in enumerate(order):
    if ex not in done: continue
    r, q, h = done[ex], by.get(ex) or [], text(folder(ex) / ".aider.chat.history.md")
    res = json.loads(text(folder(ex) / ".aider.results.json") or "{}")
    model, ran = sum((x["end"] or x["start"]) - x["start"] for x in q), [t for t in tests.get(ex, []) if t["at"] >= span[ex][0]]
    exercises.append(dict(run=run, ex=ex, lang=ex.split("/")[0], place=i + 1, build=r.get("build"), effort=r.get("effort") or "high", outcomes=r.get("outcomes"), tests=tries(ex.split("/")[0], h), passed_first=bool((r.get("outcomes") or [0])[0]), passed=any(r.get("outcomes") or []),
                          start=round(r["at"] - r["secs"], 1), wall_s=r["secs"], model_s=r1(model), tests_s=r1(sum(t["secs"] for t in ran)) if ran else None, else_s=r1(r["secs"] - model),
                          requests=len(q), lint_rounds=sum(x["kind"] == "lint" for x in q), edit_rounds=sum(x["kind"] == "edit" for x in q), summaries=sum(x["kind"] == "summary" for x in q),
                          tokens=r.get("completion_tokens"), thinking=sum(x["thinking"] or 0 for x in q), answer=sum(x["answer"] or 0 for x in q), prompt_tokens=r.get("prompt_tokens"), read=sum(x["read"] or 0 for x in q), read_again=sum(x.get("read_again") or 0 for x in q),
                          thinking_cut=sum(x["thinking_cut"] for x in q), malformed_edits=r.get("num_malformed_responses"), test_timeouts=r.get("test_timeouts"), context_full=r.get("num_exhausted_context_windows"),
                          syntax_errors=res.get("syntax_errors"), broken_off=r.get("broken_off", 0), lint_messages=h.count("# Fix any errors below, if possible")))
dest.mkdir(parents=True, exist_ok=True)
for name, table in (("requests", requests), ("exercises", exercises), ("intervals", intervals)):
    (dest / f"{run}.{name}.jsonl").write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in table))
print(f"{run}: {len(exercises)} exercises, {len(requests)} requests, {len(intervals)} stretches; requests without an exercise's name dropped, {sum(bool(r.get('broken_off')) for r in requests)} of attempts that were broken off")
