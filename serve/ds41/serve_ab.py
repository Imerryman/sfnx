"""One server on loopback, one workload, one line a request. python3 /bench/serve_ab.py LABEL [GROUP...]

Groups, in order: serial (the 15 coding cases the 52.98 tok/s baseline is the mean of), burst (two bursts of six of them), scale1, scale3, scale6 (the
first six with a self_test asked for, 1,024 tokens at most, one, three and six at a time, as the baseline's client sent them), held (the frozen prompts no policy was chosen on, one at a time), heldburst (six of them at once, twice), long (the two
2-3K-token ones). tok/s of a request: (completion tokens - 1) / (first to last content event); first reply: the first
content event after the request was sent. The server takes its settings from this process's environment.
"""
import http.client, json, os, re, signal, statistics as st, subprocess, sys, threading, time
from pathlib import Path

label, groups = sys.argv[1], sys.argv[2:] or ["serial", "burst", "held", "heldburst", "long"]
out, bench, port = Path("/out"), Path("/bench"), 8097
MODEL = "deepseek-v4.1-flash-1214-ud-q4_k_xl"
cfg = json.loads(Path("serve/sfnx-ds41.json").read_text())
cfg["args"] = ["--native", os.environ["MODEL"], "--max-context", os.environ.get("FNX_MAX_CTX", "4096"), "--spec", "5", "--lookup", "15",
               "--conversation-cache-mib", "0", "--batch", "6"]
cfg.update(log=str(out / f"{label}.engine.log"), port=port, host="127.0.0.1", exe=str(Path("bin/sfnx").resolve()),
           tokenizer=str(Path("data/tokenizer-ds41").resolve()), cwd=str(Path.cwd()))
cfg.pop("gpu", None)
(out / f"{label}.config.json").write_text(json.dumps(cfg, indent=1))
env = dict(os.environ, PYTHONPATH=f"/bench/site:{Path.cwd()}", PYTHONDONTWRITEBYTECODE="1")
t0 = time.monotonic()
server = subprocess.Popen([sys.executable, "front/server.py", "--engine", "sfnx", "--config", str(out / f"{label}.config.json"), "--no-api-key",
                           "--host", "127.0.0.1"], env=env, stdout=open(out / f"{label}.server.log", "w"), stderr=subprocess.STDOUT)


def body(content, n):
    return dict(model=MODEL, max_tokens=n, messages=[dict(role="user", content=content)], temperature=0, top_p=1, seed=42, reasoning_effort="none",
                chat_template_kwargs={"enable_thinking": False}, stream=True, stream_options={"include_usage": True})


def extended(req):
    m, = req["messages"]
    return dict(req, max_tokens=1024, messages=[dict(m, content="[extended] " + m["content"] + " After the implementation, include a function named self_test containing at least eight distinct"
                " assert-based examples that exercise the API and boundary cases. Do not call self_test.")])


def ask(name, req, sink, gate=None):
    if gate: gate.wait()
    conn, t, parts, usage, fin, start = http.client.HTTPConnection("127.0.0.1", port, timeout=600), [], [], None, None, time.monotonic()
    row = dict(label=name, request=req["messages"][0]["content"])
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(req), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200: raise RuntimeError(f"HTTP {r.status}: {r.read(300)!r}")
        while line := r.readline():
            now = time.monotonic()
            if not line.startswith(b"data:") or b"[DONE]" in line: continue
            f = json.loads(line[5:])
            if "error" in f: raise RuntimeError(str(f["error"])[:300])
            c = f["choices"][0]
            if c["finish_reason"] is not None: usage, fin = f["usage"], c["finish_reason"]
            elif c["delta"].get("content"): t.append(now), parts.append(c["delta"]["content"])
        n = usage["completion_tokens"]
        row.update(n=n, prompt=usage["prompt_tokens"], finish=fin, ttft=t[0] - start, first=t[0], last=t[-1],
                   tps=(n - 1) / (t[-1] - t[0]) if n > 1 and t[-1] > t[0] else None, text="".join(parts))
    except Exception as e:
        row["error"] = repr(e)
    finally:
        conn.close()
    sink.append(row)


def group(name, sets):
    rows = []
    for i, s in enumerate(sets):
        got, gate = [], threading.Barrier(len(s))
        ts = [threading.Thread(target=ask, args=(k, q, got, gate)) for k, q in s]
        for x in ts: x.start()
        for x in ts: x.join()
        rows += [dict(r, group=name, set=i) for r in got]
    with open(out / f"{label}.jsonl", "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    bad, ok = [r for r in rows if "error" in r], [r for r in rows if "error" not in r and r["tps"]]
    line = f"{label} {name}: {len(ok)} of {len(rows)} ok"
    if ok:
        line += f"; tok/s mean {st.mean(r['tps'] for r in ok):.2f} median {st.median(r['tps'] for r in ok):.2f} min {min(r['tps'] for r in ok):.1f}" \
                f" max {max(r['tps'] for r in ok):.1f}; first reply median {st.median(r['ttft'] for r in ok):.2f} s; {sum(r['n'] for r in ok)} tokens"
        for i in sorted({r["set"] for r in ok}):
            b = [r for r in ok if r["set"] == i]
            if len(b) > 1: line += f"; set {i}: {(sum(r['n'] for r in b) - len(b)) / (max(r['last'] for r in b) - min(r['first'] for r in b)):.1f} tok/s together"
    if bad: line += f"; FIRST ERROR {bad[0]['label']} {bad[0]['error'][:200]}"
    print(line, flush=True)
    with open(out / "summary.txt", "a") as f: f.write(line + "\n")
    return not bad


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
    code = [(f"code{i:02}", dict(r)) for i, r in enumerate(json.loads((bench / "pair-requests.json").read_text()))]
    held = [(k, body(v["text"], 600)) for k, v in json.loads((bench / "held/texts.json").read_text()).items()]
    short, long_ = [x for x in held if not x[0].startswith("long_")], [x for x in held if x[0].startswith("long_")]
    ask("warmup", body("[f7645e72366d47dd81ada53ee7b12f68] Write a Python function that reverses a string.", 128), [])
    ext = [(k.replace("code", "ext"), extended(r)) for k, r in code[:6]]
    sets = dict(scale1=[[x] for x in ext], scale3=[ext[:3], ext[3:]], scale6=[ext], serial=[[x] for x in code], burst=[code[:6], code[6:12]], held=[[x] for x in short], heldburst=[short[:6], short[6:]], long=[[x] for x in long_])
    rc = 0 if all([group(g, sets[g]) for g in groups]) else 1
finally:
    server.send_signal(signal.SIGTERM)
    try: server.wait(30)
    except subprocess.TimeoutExpired: server.kill(); server.wait()
sys.exit(rc)
