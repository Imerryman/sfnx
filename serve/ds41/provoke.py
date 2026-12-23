"""Requests that lead a server into its narrow places, and whether it comes out of them: python3 /bench/provoke.py [--label provoke] [CASE...]
(from the engine's tree, with a small page store: provoke.sh). Found by the review of the bulk reads, 2026-12-22; regression checks from then on.

  shorter   a client leaves in the middle of a long system prompt; then a prompt that begins with all that was read, but whose system prompt ends
            sooner than that read was to stop
  parked    a client leaves in the middle of a long read, another conversation needs the pages, so that what was read goes to host memory; then the
            first prompt again, and one that begins like it and ends sooner
  full      a long read arrives while another stream writes and the page store has room for little more than both; then with two streams writing
  edge      the same with one writer and a prompt that fills its last page to the end, but for its last token: the reply's first token needs a page
            of its own, when the writer has just taken the last one

Every text has codes in it, and an answer has to name them: a lane put together wrong does not know them. A case fails on an answer without its
codes, a request that errors other than by a clean refusal, or an engine that ends; then CASE.crash.txt has the last words of the engine and the
front end. summary.txt: a line a check. The front end starts a dead engine again (five minutes) for the cases that are left."""
import argparse, http.client, json, os, random, re, sys, threading, time
from pathlib import Path

sys.path[:0] = ["front/vendor"]
from strata_tokenizer import Tokenizer  # noqa: E402

d = Path("data/tokenizer-ds41")
vocab = json.loads((d / "vocab.json").read_text())
names = [None] * len(vocab)
for k, i in vocab.items(): names[i] = k
tok = Tokenizer(names, [x for x in (d / "merges.txt").read_text().split("\n") if x and not x.startswith("#version")], json.loads((d / "token_type.json").read_text()),
                pre=json.loads((d / "tokenizer.json").read_text())["pre"])
ap = argparse.ArgumentParser()
ap.add_argument("cases", nargs="*")
ap.add_argument("--label", default="provoke")
ap.add_argument("--port", type=int, default=8097)
ap.add_argument("--pool", type=int, default=int(os.environ.get("FNX_DS41_POOL_POSITIONS", "65536")))
a = ap.parse_args()
out, elog = Path("/out"), Path(os.environ["SERVER_LOG"])
slog = elog.with_name(elog.name.replace(".engine.log", ".server.log"))
MODEL, STEP, PAGE = "deepseek-v4.1-flash-1214-ud-q4_k_xl", 8192, 512   # STEP: how far a read of a system prompt goes between two stops
files = json.loads(Path("/bench/agent/repo.json").read_text())
words = tok.encode("\n".join(t for n, t in sorted(files.items()) if n.endswith((".cpp", ".hpp", ".cu", ".md")))[:900_000], parse_special=False)
rng, failed = random.Random(3), []
quick = bool(os.environ.get("REHEARSAL"))


def say(case, ok, what):
    if not ok: failed.append(case)
    line = f"{a.label} {case}: {'ok' if ok else 'FAILED'}: {what}"
    print(line, flush=True)
    with open(out / "summary.txt", "a") as f: f.write(line + "\n")


def text(n, notes, seed):
    """n tokens of this repository's text, with the notes (station: code) spread over it, unlike any other text from its first line on."""
    at = random.Random(seed).randrange(len(words) - n)
    body = words[at:at + n - 25 * len(notes) - 20]
    for k, (s, code) in reversed(list(enumerate(notes.items()))):
        i = int(len(body) * (k + 0.4) / len(notes))
        body[i:i] = tok.encode(f"\n(Note: the maintenance code of pump station {s} is {code}.)\n", parse_special=False)
    return f"Collection {seed}.\n" + tok.decode(body)


def codes(*stations): return {s: str(rng.randrange(10000, 99999)) for s in stations}


ASK = "\n\nList the maintenance code of every pump station that the notes above mention, one line each, in the form `Station: code`, and nothing else."


def send(messages, most, leave=None, temp=0.0, got=None):
    """-> dict(text, n, finish, error, ...); leave: hang up after so many seconds; got: a list that receives the time of each piece."""
    conn, parts, r = http.client.HTTPConnection("127.0.0.1", a.port, timeout=1500), [], dict(text="", n=0)
    t0 = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(dict(model=MODEL, messages=messages, max_tokens=most, temperature=temp, seed=1, stream=True, stream_options=dict(include_usage=True),
                     reasoning_effort="none", chat_template_kwargs=dict(enable_thinking=False))), {"Content-Type": "application/json"})
        if leave is not None:
            time.sleep(leave)
            return dict(r, left=True)
        resp = conn.getresponse()
        if resp.status != 200: return dict(r, error=f"HTTP {resp.status}: {resp.read(400).decode(errors='replace')}")
        while line := resp.readline():
            if not line.startswith(b"data:") or b"[DONE]" in line: continue
            f = json.loads(line[5:])
            if "error" in f: r["error"] = str(f["error"])[:400]; break
            if f.get("usage"): r.update(n=f["usage"]["completion_tokens"], prompt=f["usage"]["prompt_tokens"], cached=f["usage"]["prompt_tokens_details"]["cached_tokens"])
            for c in f.get("choices") or []:
                r["finish"] = c.get("finish_reason") or r.get("finish")
                if x := (c.get("delta") or {}).get("content"):
                    parts.append(x)
                    if got is not None: got.append(time.monotonic())
        if "finish" not in r and "error" not in r: r["error"] = "the reply broke off"
    except (OSError, http.client.HTTPException, ValueError) as e: r["error"] = repr(e)
    finally: conn.close()
    return dict(r, text="".join(parts), secs=round(time.monotonic() - t0, 1))


def since(path, mark):
    with open(path, errors="replace") as f:
        f.seek(mark)
        return f.read()


def dead(mark):   # what the front end says when the engine is gone
    return re.findall(r"\[sfnx\] .*(?:engine (?:had stopped|stopped|died|ended|exited|is unavailable)|starting it again|starts the engine again|exit code).*", since(slog, mark))


def watched(case, f, last_one=False):
    """Runs a case; an engine that ended is a failure with its last words kept, and is waited for."""
    m_s, m_e = slog.stat().st_size, elog.stat().st_size
    try: f(case)
    except Exception as e: say(case, False, f"the check itself: {e!r}")
    time.sleep(1)
    r = {} if last_one and dead(m_s) else send([dict(role="user", content="Say OK.")], 8)   # (this has a dead engine loaded again: five minutes)
    if gone := dead(m_s):
        (out / f"{case}.crash.txt").write_text("== engine\n" + "\n".join(since(elog, m_e).splitlines()[-120:]) + "\n== front end\n" + "\n".join(since(slog, m_s).splitlines()[-60:]) + "\n")
        last = [l for l in since(elog, m_e).splitlines() if re.search(r"error|terminate|what\(\)|throw|K/V pool|has to be read|outgrew", l, re.I)]
        say(case, False, f"THE ENGINE ENDED: {gone[0][:160]} | engine: {(last or ['-'])[-1][:240]}")
    elif "error" in r: say(case, False, f"afterwards a small request fails: {r['error'][:200]}")


def named(r, want): return [s for s, c in want.items() if re.search(rf"{s}\W+{c}", r.get("text", ""))]


def judged(case, r, want, what):
    have = named(r, want)
    if "error" in r: say(case, False, f"{what}: {r['error'][:240]}")
    else: say(case, quick or len(have) == len(want), f"{what}: {len(have)} of {len(want)} codes, {r.get('cached')} of {r.get('prompt')} tokens held, {r['secs']} s" + ("" if len(have) == len(want) else f"; said {r['text'][:160]!r}"))


def read_and_leave(messages, leave):
    """Hangs up after `leave` seconds -> how many tokens the engine had read by the time it noticed, by its own log (0: it does not say)."""
    mark = elog.stat().st_size
    send(messages, 50, leave=leave)
    end, last = time.monotonic() + (2 if quick else 9), 0
    while time.monotonic() < end:
        time.sleep(0.5)
        for n, at in re.findall(r"ds41 bulk: (\d+) rows at (\d+)", since(elog, mark)): last = int(n) + int(at)
    return last


def shorter(case):
    for k, leave in enumerate((1.0,) if quick else (6.0, 1.2, 10.5, 3.6)):
        want = codes("Cedar", "Fir", "Elm", "Birch")
        system = text(40_000, {**want, **codes("Rowan", "Aspen", "Larch", "Maple")}, 100 + k)
        read = read_and_leave([dict(role="system", content=system), dict(role="user", content="Hello.")], leave)
        if quick: read = 12_288
        if read % STEP == 0:
            print(f"left after {leave} s: {read} tokens read, at one of the read's own stops: not the case", flush=True)
            continue
        end = read + (STEP - read % STEP) // 2
        ids = tok.encode(system, parse_special=False)
        short = tok.decode(ids[:end])
        want = {s: c for s, c in want.items() if c in short[:len(tok.decode(ids[:read - 200]))]}
        more = codes("Hazel", "Alder")   # (two user turns: its last stop lies past where the first read was to go, the end of its system prompt before that)
        r = send([dict(role="system", content=short), dict(role="user", content=text(24_000, more, 200 + k)), dict(role="assistant", content="I have read it."), dict(role="user", content=ASK.strip())], 120)
        judged(case, r, {**want, **more}, f"left after {read} tokens of a system prompt of 40,000; then one of about {end}")
        if "error" in r: return


def parked(case):
    n = int(a.pool * 0.75)
    for k, sooner in enumerate((False, True)):
        want = codes("Cedar", "Fir", "Elm", "Birch", "Dogwood", "Hazel", "Alder")
        body = text(n, want, 300 + k)
        read = read_and_leave([dict(role="user", content=body + ASK)], 1.0 if quick else 9.0)
        other = codes("Rowan", "Aspen")
        mark = elog.stat().st_size
        judged(case, send([dict(role="user", content=text(n, other, 400 + k) + ASK)], 60), other, f"another conversation of {n} tokens after {read} of {n} read")
        went = re.findall(r"(?:conversation parked|parked [^\n]*)", since(elog, mark))
        if sooner:
            ids = tok.encode(body, parse_special=False)
            body = tok.decode(ids[:read + (n - read) // 2] if read else ids[:n // 2])
            want = {s: c for s, c in want.items() if c in body}
        mark = elog.stat().st_size
        r = send([dict(role="user", content=body + ASK)], 120)
        back = re.findall(r"conversation cache: restored \d+ tokens", since(elog, mark))
        judged(case, r, want, f"back to {'one that begins like' if sooner else ''} the first ({'parked' if went else 'NOT parked'}, {back[0].split(': ')[1] if back else 'nothing restored'})")
        if "error" in r: return


def exactly(n, want, seed):
    """A message that makes a prompt of exactly n tokens."""
    r = send([dict(role="user", content="Say OK.")], 1)
    if "prompt" not in r: raise RuntimeError(f"a small request fails: {r.get('error')}")
    n, body, pad = n - r["prompt"] + len(tok.encode("Say OK.", parse_special=False)), text(n - 120, want, seed), 0
    for _ in range(8):
        t = body + "\nPadding:" + " a" * pad + ASK
        if not (short := n - len(tok.encode(t, parse_special=False))): return t
        pad = max(0, pad + short)
    raise RuntimeError("no padding makes that length")


def crowd(case, writers, n, exact=False):
    """A read of about n tokens (exact: n to the token) into a store that writers empty meanwhile -> whether every request came through."""
    want, times, said = codes("Cedar", "Fir", "Elm", "Birch", "Dogwood"), [[] for _ in range(writers)], [None] * writers
    message = exactly(n, want, 600 + writers) if exact else text(n - 60, want, 500 + writers) + ASK

    def write(i):
        said[i] = send([dict(role="user", content=f"Series {case} {writers}{i}. List the whole numbers from {1 + 5000 * i} to {5000 + 5000 * i}, separated by spaces. Every one of them, and nothing else.")], 9000, got=times[i])
    ts = [threading.Thread(target=write, args=(i,)) for i in range(writers)]
    for t in ts: t.start()
    while not all(len(x) > 20 for x in times) and any(t.is_alive() for t in ts): time.sleep(0.2)
    held = [len(x) for x in times]
    mark, t0 = elog.stat().st_size, time.monotonic()
    r = send([dict(role="user", content=message)], 100)
    t1 = time.monotonic()
    for t in ts: t.join()
    during = [sum(t0 < y < t1 for y in x) for x in times]
    short = re.findall(r"K/V pool[^\n]*", since(elog, mark))
    what = (f"{writers} writing ({held} pieces so far), a read of {r.get('prompt') or f'about {n}'} tokens into a store of {a.pool}: they wrote {during} pieces meanwhile"
            + (f"; engine: {short[-1][:150]}" if short else "; the store never ran short"))
    if exact and "prompt" in r and r["prompt"] != n: say(case, False, f"the prompt has {r['prompt']} tokens, not {n}: not the case")
    if "error" in r and re.search(r"pool|room|full|context", r["error"]) and all(s and "error" not in s for s in said): say(case, True, f"{what}; the read was refused: {r['error'][:160]}")
    else: judged(case, r, want, what)
    for i, s in enumerate(said):
        if s is None or "error" in s: say(case, False, f"writer {i} of {writers}: {(s or {}).get('error', 'no reply')[:240]}")
    return "error" not in r and not any("error" in (s or dict(error=1)) for s in said)


def full(case):   # what the store takes beside the writers when it is asked, and little more
    for writers in (1,) if quick else (1, 2):
        if not crowd(case, writers, a.pool - PAGE * (4 + 3 * writers) - 200): return


def edge(case): crowd(case, 1, a.pool - PAGE * 5 + 1, exact=True)


every = dict(shorter=shorter, parked=parked, full=full, edge=edge)
if bad := [c for c in a.cases if c not in every]: sys.exit(f"no such case: {bad}")
todo = list(a.cases or every)
for c in todo:
    if (out / "yield").exists(): print("gave the cards up before", c, flush=True); break
    watched(c, every[c], c == todo[-1])
sys.exit(3 if failed else 0)
