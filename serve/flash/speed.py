"""A short speed test of Flash on somebody else's engine: one coding task, one prose task, both kinds at once, one 8k read.

    speed.py ids URL PROMPTS.json IDS.json                 texts to token ids, by a llama-server with the model's own template and tokenizer
    speed.py llama URL IDS.json OUT_DIR [--record FILE]    against llama-server; with --record first the same prompts all at once, picks recorded
    speed.py maya IDS.json OUT_DIR -- COMMAND ...          against maya-nemochonk --serve on its stdin and stdout; the same prompts again, to their end

Both engines get the same ids, greedy. Maya drafts only while it serves one conversation, so there the pair runs one after the other. A line per
answer goes to OUT_DIR/results.jsonl as it ends. Only the standard library is used."""
import json, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

ALONE = ("lru", "letter")
PAIR = ("toposort", "plan")
READ = "agent_b"
SHORT, ANSWER, LONG = 300, 100, 2500   # tokens written alone or as a pair, after the read, and at most when answers may end by themselves
WORK_S = 14 * 60                       # Maya's arm stops by itself after this long


def post(url, path, body, timeout):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f: return json.loads(f.read())


class Log:
    def __init__(s, out):
        s.out = Path(out); s.out.mkdir(parents=True, exist_ok=True)
        s.f, s.lock = open(s.out / "results.jsonl", "a"), threading.Lock()

    def add(s, **r):
        with s.lock:
            s.f.write(json.dumps(r) + "\n"); s.f.flush()
            show = {k: v for k, v in r.items() if k not in ("tokens", "raw", "text")}
            print(time.strftime("%H:%M:%S"), json.dumps(show), flush=True)


def ids(url, prompts, out):
    P, I = json.loads(Path(prompts).read_text()), {}
    for n in (*ALONE, *PAIR, READ):
        text = post(url, "/apply-template", {k: P[n][k] for k in ("messages", "tools") if k in P[n]}, 60)["prompt"]
        I[n] = post(url, "/tokenize", dict(content=text, add_special=True, parse_special=True), 60)["tokens"]   # the server leaves <s> to the tokenizer
        print(n, len(I[n]), "tokens, starts", I[n][:4], "ends", I[n][-4:])
        assert I[n][0] == 1 and I[n].count(1) == 1, "one beginning-of-text token, from the template"
    Path(out).write_text(json.dumps(I))


def together(jobs):
    ts = [threading.Thread(target=f, args=a) for f, *a in jobs]
    for t in ts: t.start()
    for t in ts: t.join()


def phases(one, picks=None):
    """the measurements in the order of their worth, should the time run out. one(part, name, slot, tokens to write)"""
    one("warm", "letter", 0, 8)
    if picks: picks()
    for i, n in enumerate(ALONE): one("alone", n, i, SHORT)
    together([(one, "pair", n, i, SHORT) for i, n in enumerate(PAIR)])
    one("read", READ, 0, ANSWER)


def llama(url, I, out, record):
    log, on = Log(out), Path(record + ".on") if record else None

    def one(part, name, slot, most, timeout=600):
        t0 = time.time()
        try:
            r = post(url, "/completion", dict(prompt=I[name], n_predict=most, temperature=0.0, cache_prompt=False, id_slot=slot, return_tokens=True), timeout)
        except (OSError, urllib.error.HTTPError) as e:
            log.add(part=part, name=name, slot=slot, start=t0, end=time.time(), error=repr(e)); return
        t = r.get("timings", {})
        log.add(part=part, name=name, slot=slot, start=t0, end=time.time(), read=t.get("prompt_n"), read_s=round(t.get("prompt_ms", 0) / 1e3, 3),
                read_rate=round(t.get("prompt_per_second") or 0, 1), wrote=t.get("predicted_n"), write_s=round(t.get("predicted_ms", 0) / 1e3, 3),
                write_rate=round(t.get("predicted_per_second") or 0, 2), offered=t.get("draft_n"), kept=t.get("draft_n_accepted"), end_by=r.get("stop_type"),
                text=r.get("content"), tokens=r.get("tokens"), raw=t)

    def picks():   # each to its own end or LONG tokens, for at most seven minutes
        on.touch()
        together([(one, "picks", n, i, LONG, 420) for i, n in enumerate((*ALONE, *PAIR, READ))])
        on.unlink(missing_ok=True)
    if on: on.unlink(missing_ok=True)
    phases(one, picks if on else None)


def maya(I, out, cmd):
    log = Log(out)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log.out / "maya.err", "w"), text=True, bufsize=1)
    lines, got, ready, multi, until = open(log.out / "maya.out", "w"), {}, threading.Event(), [False], [0.0]

    def reader():
        for line in p.stdout:
            f = line.split()
            if not f: continue
            if f[0] != "T": lines.write(f"{time.time():.3f} {line}"); lines.flush()
            if f[0] == "READY": multi[0] = "multi=" in line; ready.set(); until[0] = time.time() + WORK_S
            if f[0] in ("T", "PP", "DONE", "ERR") and got:
                rid = f[1] if multi[0] else next(iter(got))
                q, g = f[2:] if multi[0] else f[1:], got.get(rid)
                if g is None: continue
                if f[0] == "T": g["tokens"].append(int(q[0])); g["times"].append(time.time())
                elif f[0] == "ERR": g["error"] = " ".join(q)
                elif f[0] == "DONE": g["done"] = q; g["ev"].set()
        ready.set()
        for g in got.values(): g["ev"].set()
    threading.Thread(target=reader, daemon=True).start()
    t0 = time.time()
    ready.wait()
    if p.poll() is not None or not lines: log.add(part="load", error=f"the engine ended with {p.poll()}"); return 1
    log.add(part="load", load_s=round(time.time() - t0, 1))
    n, put = [0], threading.Lock()

    def one(part, name, slot, most):
        left = until[0] - time.time()
        if left < 10: log.add(part=part, name=name, error="no time left"); return
        g = dict(tokens=[], times=[], ev=threading.Event(), done=None, error=None)
        with put:
            n[0] += 1
            rid = str(n[0])
            if not multi[0]: got.clear()   # one conversation at a time: a pair then runs one after the other
            got[rid] = g
            t0 = time.time()
            p.stdin.write(f"GEN {most} " + (f"rid={rid} " if multi[0] else "") + f"temperature=0 cold=1 {','.join(map(str, I[name]))}\n")
            p.stdin.flush()
            lines.write(f"{t0:.3f} BEGIN {part} {name}\n")
            if not multi[0] and not g["ev"].wait(left): p.stdin.write("STOP\n"); p.stdin.flush()   # out of time: keep what is there
            if not multi[0]: g["ev"].wait(60)
        g["ev"].wait(60 if not multi[0] else left)
        d, k = g["done"] or [], len(g["tokens"])
        r = dict(part=part, name=name, slot=slot, start=t0, end=time.time(), wrote=k, first_s=round(g["times"][0] - t0, 3) if k else None,
                 write_rate_seen=round((k - 1) / (g["times"][-1] - g["times"][0]), 2) if k > 2 else None, tokens=g["tokens"], raw=d, error=g["error"])
        if len(d) >= 5:   # DONE <written> <prompt> <prompt_ms> <decode_ms> <finish> 0 0 <reused> <hits> <lookups>
            w, r["read"], pm, dm = int(d[0]), int(d[1]), float(d[2]), float(d[3])
            r.update(read_s=pm / 1e3, read_rate=round(1e3 * r["read"] / pm, 1) if pm else None, write_s=dm / 1e3, write_rate=round(1e3 * w / dm, 2) if dm else None, end_by=d[4])
        log.add(**r)
    phases(one)
    for n_ in (*ALONE, *PAIR): one("long", n_, 0, LONG)
    p.stdin.write("QUIT\n"); p.stdin.flush()   # a clean end: it saves its experts' counts
    try: p.wait(120)
    except subprocess.TimeoutExpired: p.kill()
    return 0


def main():
    a = sys.argv[1:]
    if a[0] == "ids": ids(*a[1:4])
    elif a[0] == "llama": llama(a[1], json.loads(Path(a[2]).read_text()), a[3], a[5] if len(a) > 5 else None)
    elif a[0] == "maya": sys.exit(maya(json.loads(Path(a[1]).read_text()), a[2], a[a.index("--") + 1:]))


if __name__ == "__main__":
    main()
