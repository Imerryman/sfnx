"""One server on loopback, one workload, one line a request. python3 /bench/serve_ab.py LABEL [GROUP...]

Groups, in order: serial (the 15 coding cases the 52.98 tok/s baseline is the mean of), burst (two bursts of six of them), scale1, scale3, scale6 (the
first six with a self_test asked for, 1,024 tokens at most, one, three and six at a time, as the baseline's client sent them), held (the frozen prompts no policy was chosen on, one at a time), heldburst (six of them at once, twice), long (the two
2-3K-token ones), agent1 and agent2 (serve/ds41/agent_turns.py: a long conversation read, then short turns of it; a second one that shares
its system prompt, then both at once), cut1 (behind agent1: it goes on for six turns, every other reply cut off after 24 tokens, as a client does that stops one or
renders it anew: how much the turn behind reads again), fan (five new conversations at once behind that agent's system prompt and tools, as sub-agents are
started: one of them at most may have to read it), cancel (bench/long/l_64k.json, serve/ds41/long_prompts.py: a client that leaves in the middle of a long
read, a short request right behind it, then the long one again, whose answer has to name every code in the text). TEMP: the temperature of all but the coding cases (0). CONV_CACHE_MIB: host memory for
conversations (0). FRONT_CPUS=17,53: where the front end's threads run (the engine picks its own). tok/s of a request: (completion tokens - 1) / (first to last content event); first reply: the first
content event after the request was sent. The server takes its settings from this process's environment.
"""
import http.client, json, os, re, signal, statistics as st, subprocess, sys, threading, time
from pathlib import Path

label, out, bench, port = "", Path("/out"), Path("/bench"), 8097
# What a group needs, before the five minutes of a load
NEEDS = dict(agent1=["agent/a.json"], cut1=["agent/a.json"], fan=["agent/a.json"], agent2=["agent/a.json", "agent/b.json"], cancel=["long/l_64k.json"], **dict.fromkeys(["serial", "burst", "scale1", "scale3", "scale6"], ["pair-requests.json"]),
             **dict.fromkeys(["held", "heldburst", "long"], ["held/texts.json"]))


def name_of(path):
    """The name a run goes by: its file's, so that two files of the model are never taken for one another. Without a file, the one that is served."""
    m = re.match(r"(.+?)(-\d{5}-of-\d{5})?\.gguf$", Path(path or "").name)
    return m[1].lower() if m else "deepseek-v4.1-flash-1214-ud-q4_k_xl"


MODEL = name_of(os.environ.get("MODEL"))
TEMP = float(os.environ.get("TEMP", "0"))


def body(content, n):
    return dict(model=MODEL, max_tokens=n, messages=[dict(role="user", content=content)], temperature=TEMP, top_p=1, seed=42, reasoning_effort="none",
                chat_template_kwargs={"enable_thinking": False}, stream=True, stream_options={"include_usage": True})


def extended(req):
    m, = req["messages"]
    return dict(req, max_tokens=1024, messages=[dict(m, content="[extended] " + m["content"] + " After the implementation, include a function named self_test containing at least eight distinct"
                " assert-based examples that exercise the API and boundary cases. Do not call self_test.")])


def ask(name, req, sink, gate=None, leave=None):   # leave: hang up after so many seconds
    if gate: gate.wait()
    conn, t, parts, usage, fin, start = http.client.HTTPConnection("127.0.0.1", port, timeout=1800), [], [], None, None, time.monotonic()
    row, calls, timings = dict(label=name, request=req["messages"][-1]["content"]), {}, None
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(req), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200: raise RuntimeError(f"HTTP {r.status}: {r.read(300)!r}")
        if leave:
            time.sleep(leave)
            raise EOFError("hung up")
        whole = False
        while line := r.readline():
            now = time.monotonic()
            if not line.startswith(b"data:"): continue
            if line[5:].strip() == b"[DONE]":
                whole = True
                break
            f = json.loads(line[5:])
            if "error" in f: raise RuntimeError(str(f["error"])[:300])
            c = f["choices"][0]
            if c["finish_reason"] is not None: usage, fin, timings = f["usage"], c["finish_reason"], f.get("timings")
            elif c["delta"].get("content"): t.append(now), parts.append(c["delta"]["content"])
            for d in c["delta"].get("tool_calls") or []:
                t.append(now)
                call = calls.setdefault(d["index"], dict(id="", type="function", function=dict(name="", arguments="")))
                call["id"] = d.get("id") or call["id"]
                for k, v in d.get("function", {}).items(): call["function"][k] += v
        if not whole: raise RuntimeError("the stream ended before its [DONE]")
        n = usage["completion_tokens"]
        row.update(n=n, prompt=usage["prompt_tokens"], finish=fin, ttft=t[0] - start, first=t[0], last=t[-1], cached=usage["prompt_tokens_details"]["cached_tokens"],
                   tps=(n - 1) / (t[-1] - t[0]) if n > 1 and t[-1] > t[0] else None, text="".join(parts), calls=list(calls.values()), timings=timings)
    except Exception as e:
        row["error"] = repr(e)
    finally:
        conn.close()
    sink.append(row)


def cancel():
    d, rows = json.loads((bench / "long/l_64k.json").read_text()), []
    long_, short_ = dict(body(d["text"], 200), temperature=0), dict(body("Name three prime numbers.", 40), temperature=0)
    for leave in (4, 12):
        ask(f"left after {leave} s", long_, rows, leave=leave)
        ask("the short one behind it", short_, rows)
    ask("the long one again", long_, rows)
    ask("a turn of it", dict(long_, messages=long_["messages"] + [dict(role="assistant", content=rows[-1].get("text", "")), dict(role="user", content="And only Elm's?")]), rows)
    with open(out / f"{label}.jsonl", "a") as f:
        for r in rows: f.write(json.dumps(dict(r, group="cancel", request="")) + "\n")
    codes = {s: c for s, (c, _) in d["codes"].items()}
    again, turn = rows[-2], rows[-1]
    found = [s for s, c in codes.items() if c in again.get("text", "")]
    short = [r for r in rows if r["label"].startswith("the short")]
    ok = len(rows) == 6 and all("ttft" in r for r in short) and 0 < len(codes) == len(found) and codes["Elm"] in turn.get("text", "")
    line = f"{label} cancel: a short request answered " + " and ".join(f"{r['ttft']:.2f} s" for r in rows if r["label"].startswith("the short") and "ttft" in r) + \
           f" after the long read was dropped; the long one again: {again.get('cached')} of {again.get('prompt')} tokens held, first reply {again.get('ttft', 0):.1f} s, codes {len(found)} of {len(codes)}; its next turn {'right' if codes['Elm'] in turn.get('text', '') else 'WRONG'} in {turn.get('ttft', 0):.2f} s"
    print(line, flush=True)
    with open(out / "summary.txt", "a") as f: f.write(line + "\n")
    return ok


class Agent:   # a conversation: what it asks next, what came back, and the tool's answer to that
    def __init__(self, name):
        d = json.loads((bench / f"agent/{name}.json").read_text())
        self.name, self.messages, self.outputs, self.tools, self.at = name, d["messages"], d["outputs"], d["tools"], 0

    def turn(self, sink, gate=None, most=400):
        got = []
        ask(f"{self.name}{self.at}", dict(body("", most), messages=self.messages, tools=self.tools), got, gate)
        r, = got
        r["request"] = f"turn {self.at}"
        sink.append(r)
        if "error" in r: raise RuntimeError(r["error"])
        said = dict(role="assistant", content=r["text"] or None)
        whole = r["finish"] == "tool_calls"
        self.messages += [dict(said, tool_calls=r["calls"]) if whole else dict(said, content=r["text"] or "(cut off)")]
        for c in r["calls"] if whole else [None]:   # as an agent's client sends it back, word for word
            self.messages.append(dict(role="tool", tool_call_id=c["id"], content=self.outputs[self.at]) if c else dict(role="user", content=self.outputs[self.at]))
        self.at += 1


def busy(begin, end):
    """What the engine's cards and CPU pool did from begin to end (time.monotonic), by its lines of FNX_DS41_BUSY=1; empty without them."""
    sums, whole = {}, 0
    for m in re.finditer(r"^sfnx busy ([\d.]+) to ([\d.]+) s: (.*)", (out / f"{label}.engine.log").read_text(errors="replace"), re.M):
        t = min(end, float(m[2])) - max(begin, float(m[1]))
        if t <= 0: continue
        whole += t
        for part in m[3].split("; "):
            who = "the CPU pool" if part.startswith("cpu pool") else part[:7]
            for what, pct in re.findall(r"([a-z-]+) (\d+)%", part): sums[who, what] = sums.get((who, what), 0) + t * int(pct)
    return "; ".join(f"{who} " + ", ".join(f"{what} {v / whole:.0f}%" for (w, what), v in sums.items() if w == who) for who in dict.fromkeys(w for w, _ in sums)) if whole else ""


alone = {}   # agent: tokens a second over whole turns, reads and all, with nobody beside it


def cut_replies(name, a, turns):
    rows = []
    for k in range(turns): a.turn(rows, most=400 if k % 2 else 24)
    with open(out / f"{label}.jsonl", "a") as f:
        for r in rows: f.write(json.dumps(dict(r, group=name)) + "\n")
    behind = [(r["prompt"] - r["cached"], r["prompt"] - was["prompt"], r["timings"]["prompt_ms"] / 1e3, r["ttft"]) for was, r in list(zip(rows, rows[1:]))[::2] if was["finish"] == "length"]
    line = f"{label} {name}: {len(behind)} turns behind a cut reply: " + "; ".join(f"read {n} tokens, {new} of them past the last prompt's end, in {ms:.2f} s, first reply {t:.2f} s" for n, new, ms, t in behind)
    print(line, flush=True)
    with open(out / "summary.txt", "a") as f: f.write(line + "\n")
    return 0 < turns == len(rows) and bool(behind)


def fan(name):
    d, rows = json.loads((bench / "agent/a.json").read_text()), []
    tasks = ["Name three prime numbers.", "What does `git bisect` do? One sentence.", "Write a Python one-liner that sums a list.", "Which HTTP status says that a resource is gone?",
             "Give the time complexity of a binary search."]
    ts = [threading.Thread(target=ask, args=(f"sub{i}", dict(body(t, 60), messages=[d["messages"][0], dict(role="user", content=t)], tools=d["tools"]), rows)) for i, t in enumerate(tasks)]
    begin = time.monotonic()
    for x in ts: x.start()
    for x in ts: x.join()
    with open(out / f"{label}.jsonl", "a") as f:
        for r in rows: f.write(json.dumps(dict(r, group=name)) + "\n")
    good = sorted((r for r in rows if "error" not in r), key=lambda r: r["ttft"])
    own = [r["prompt"] - r["cached"] for r in good]
    line = f"{label} {name}: {len(good)} of {len(tasks)} new conversations behind one system prompt, tokens each had to read " + ", ".join(map(str, own)) + \
           "; first replies " + ", ".join(f"{r['ttft']:.2f}" for r in good) + f" s, all through after {time.monotonic() - begin:.1f} s"
    print(line, flush=True)
    with open(out / "summary.txt", "a") as f: f.write(line + "\n")
    return len(good) == len(tasks) and (sum(n > 2000 for n in own) <= 1 or "REHEARSAL" in os.environ)


def agents(name, who, turns):   # all of `who` at once, each as fast as it can; the first request of each is its long read
    rows = []
    def play(a):
        for _ in range(turns): a.turn(rows)
    ts = [threading.Thread(target=play, args=(a,)) for a in who]
    for x in ts: x.start()
    for x in ts: x.join()
    with open(out / f"{label}.jsonl", "a") as f:
        for r in rows: f.write(json.dumps(dict(r, group=name)) + "\n")
    ok = [r for r in rows if "error" not in r and r.get("timings")]
    line = f"{label} {name}: {len(ok)} of {turns * len(who)} turns"
    for r in ok:
        if r["prompt"] - r["cached"] >= 2000: line += f"; {r['label']} read {r['prompt'] - r['cached']} of {r['prompt']} tokens in {r['timings']['prompt_ms'] / 1e3:.1f} s"
    short = [r for r in ok if r["prompt"] - r["cached"] < 2000]
    # What all of them wrote a second while every one was at it, reads and all: a turn that goes on past the first to end counts by its share
    sent = lambda r: r["first"] - r["ttft"]
    mine = {a.name: [r for r in short if r["label"].startswith(a.name)] for a in who}
    begin = max((min(sent(r) for r in m) for m in mine.values() if m), default=0)
    end = min((max(r["last"] for r in m) for m in mine.values() if m), default=0)
    share = lambda r: max(0, min(end, r["last"]) - max(begin, sent(r))) / (r["last"] - sent(r))
    wrote = {k: sum(r["n"] * share(r) for r in m) for k, m in mine.items()}
    together = sum(wrote.values()) / (end - begin) if end > begin else 0
    short = [r for r in short if share(r) == 1]
    if short:
        med = lambda f: st.median(f(r) for r in short)
        line += (f"; the {len(short)} short turns, medians: {med(lambda r: r['prompt'] - r['cached']):.0f} new tokens of {med(lambda r: r['prompt']):.0f}, first reply {med(lambda r: r['ttft']):.2f} s"
                 f" (read {med(lambda r: r['timings']['prompt_ms']) / 1e3:.2f}), {med(lambda r: r['n']):.0f} written at {med(lambda r: r['timings']['predicted_per_second']):.1f} tok/s,"
                 f" a turn {med(lambda r: r['last'] - r['first'] + r['ttft']):.2f} s; all written tokens over all of these turns' time {sum(r['n'] for r in short) / sum(r['last'] - r['first'] + r['ttft'] for r in short):.1f} a second and stream")
        if len(who) == 1: alone[who[0].name] = together
        line += f"; {'both agents together' if len(who) > 1 else 'the agent'} {together:.1f} tok/s, reads included"
        if len(who) > 1 and all(a.name in alone for a in who):
            line += f", {sum(n / alone[k] for k, n in wrote.items()) / (end - begin):.2f} times what they write one after the other"
        if use := busy(begin, end): line += f"; meanwhile {use}"
    print(line, flush=True)
    with open(out / "summary.txt", "a") as f: f.write(line + "\n")
    return 0 < turns * len(who) == len(ok)


def group(name, sets):
    rows, want = [], sum(map(len, sets))   # (a request whose thread died left no row at all)
    for i, s in enumerate(sets):
        got, gate = [], threading.Barrier(max(1, len(s)))
        ts = [threading.Thread(target=ask, args=(k, q, got, gate)) for k, q in s]
        for x in ts: x.start()
        for x in ts: x.join()
        rows += [dict(r, group=name, set=i) for r in got]
    with open(out / f"{label}.jsonl", "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    bad, ok = [r for r in rows if "error" in r], [r for r in rows if "error" not in r and r["tps"]]
    line = f"{label} {name}: {len(ok)} of {want} ok"
    if ok:
        line += f"; tok/s mean {st.mean(r['tps'] for r in ok):.2f} median {st.median(r['tps'] for r in ok):.2f} min {min(r['tps'] for r in ok):.1f}" \
                f" max {max(r['tps'] for r in ok):.1f}; first reply median {st.median(r['ttft'] for r in ok):.2f} s; {sum(r['n'] for r in ok)} tokens"
        for i in sorted({r["set"] for r in ok}):
            b = [r for r in ok if r["set"] == i]
            if len(b) > 1:
                line += f"; set {i}: {(sum(r['n'] for r in b) - len(b)) / (max(r['last'] for r in b) - min(r['first'] for r in b)):.1f} tok/s together"
                if use := busy(min(r["first"] for r in b), max(r["last"] for r in b)): line += f" ({use})"
    if bad: line += f"; FIRST ERROR {bad[0]['label']} {bad[0]['error'][:200]}"
    print(line, flush=True)
    with open(out / "summary.txt", "a") as f: f.write(line + "\n")
    return 0 < want == len(rows) and not bad


def texts(groups):
    """The requests of the groups that take them from a file, and only their files (NEEDS)."""
    need = {f for g in groups for f in NEEDS[g]}
    code = json.loads((bench / "pair-requests.json").read_text()) if "pair-requests.json" in need else []
    held = json.loads((bench / "held/texts.json").read_text()) if "held/texts.json" in need else {}
    return [(f"code{i:02}", dict(r)) for i, r in enumerate(code)], [(k, body(v["text"], 600)) for k, v in held.items()]


def main(name, groups):
    global label
    label, groups = name, groups or ["serial", "burst", "held", "heldburst", "long"]
    if bad := [g for g in groups if g not in NEEDS] or [f for g in groups for f in NEEDS[g] if not (bench / f).is_file()]: sys.exit(f"no such group or file: {bad}")
    if bad := [g for g in ("agent2", "cut1") if g in groups and "agent1" not in groups[:groups.index(g)]]: sys.exit(f"{bad[0]} goes on from agent1")
    if (turns := int(os.environ.get("AGENT_TURNS", "12"))) < 1: sys.exit("AGENT_TURNS: a turn at least")
    cfg = json.loads(Path("serve/sfnx-ds41.json").read_text())
    cfg["args"] = ["--native", os.environ["MODEL"], "--max-context", os.environ.get("FNX_MAX_CTX", "4096"), "--spec", "5", "--lookup", "15",
                   "--conversation-cache-mib", os.environ.get("CONV_CACHE_MIB", "0"), "--batch", "6"]
    cfg.update(log=str(out / f"{label}.engine.log"), port=port, host="127.0.0.1", exe=str(Path("bin/sfnx").resolve()),
               tokenizer=str(Path("data/tokenizer-ds41").resolve()), cwd=str(Path.cwd()), model_name=MODEL)
    cfg.pop("gpu", None), cfg.pop("env", None)   # (this process's settings are the ones to try: the front end would let the profile's win)
    if times := os.environ.get("GIVEWAY"):   # a long read gives way to turns with fewer tokens to read, so many times
        cfg.update(giveway_new_tokens=True, giveway_times=int(times))
    (out / f"{label}.config.json").write_text(json.dumps(cfg, indent=1))
    env = dict(os.environ, PYTHONPATH=f"/bench/site:{Path.cwd()}", PYTHONDONTWRITEBYTECODE="1")
    t0 = time.monotonic()
    server = subprocess.Popen([sys.executable, "front/server.py", "--engine", "sfnx", "--config", str(out / f"{label}.config.json"), "--no-api-key",
                               "--host", "127.0.0.1"], env=env, stdout=open(out / f"{label}.server.log", "w"), stderr=subprocess.STDOUT)

    rc = 1
    try:
        while True:   # /health answers once the engine is ready
            if server.poll() is not None: raise SystemExit(f"the server ended with {server.returncode} before it was ready")
            if time.monotonic() - t0 > float(os.environ.get("SERVE_LIMIT", 900)): raise SystemExit("the server was not ready in time")
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=3); c.request("GET", "/health"); h = json.loads(c.getresponse().read()); c.close()
                if h.get("loaded"): break
            except (OSError, ValueError, http.client.HTTPException): pass
            time.sleep(1)
        with open(out / "summary.txt", "a") as f: f.write(f"{label} ready after {time.monotonic() - t0:.0f} s\n")
        if cpus := os.environ.get("FRONT_CPUS"):   # now, not at its start: the engine would have inherited them, and its CPU pool with it
            for tid in os.listdir(f"/proc/{server.pid}/task"): os.sched_setaffinity(int(tid), {int(c) for c in cpus.split(",")})
        code, held = texts(groups)
        short, long_ = [x for x in held if not x[0].startswith("long_")], [x for x in held if x[0].startswith("long_")]
        ask("warmup", body("[f7645e72366d47dd81ada53ee7b12f68] Write a Python function that reverses a string.", 128), [])
        ext = [(k.replace("code", "ext"), extended(r)) for k, r in code[:6]]
        sets = dict(scale1=[[x] for x in ext], scale3=[ext[:3], ext[3:]], scale6=[ext], serial=[[x] for x in code], burst=[code[:6], code[6:12]], held=[[x] for x in short], heldburst=[short[:6], short[6:]], long=[[x] for x in long_])
        ok = True
        for g in groups:
            if g == "agent1": a = Agent("a"); ok &= agents(g, [a], turns)
            elif g == "agent2": b = Agent("b"); ok &= agents(g + " second conversation", [b], max(2, turns * 2 // 3)) and agents(g, [a, b], turns)
            elif g == "cut1": ok &= cut_replies(g, a, 6)
            elif g == "fan": ok &= fan(g)
            elif g == "cancel": ok &= cancel()
            else: ok &= group(g, sets[g])
        rc = 0 if ok else 1
    finally:
        server.send_signal(signal.SIGTERM)
        try: server.wait(30)
        except subprocess.TimeoutExpired: server.kill(); server.wait()
    return rc


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
