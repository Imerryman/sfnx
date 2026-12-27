"""One server on loopback, then the steps against it, one after another: python3 /bench/served_steps.py LABEL STEP...

A step is a command line; it finds the server in SERVER_URL and the engine's log in SERVER_LOG. "SECONDS:command" gives it a limit (1800). Before
each step it looks for /out/yield (hold.sh writes it when somebody else waits for the cards) and stops there. The server takes its settings from
this process's environment, as serve_ab.py's does: MODEL, FNX_*, CONV_CACHE_MIB, FRONT_CPUS, SERVE_LIMIT; CONFIG=file.json: from that service's own
config instead; CFG="KEY=JSON ...": single keys of it. LABEL.ready exists while it answers."""
import http.client, json, os, re, signal, subprocess, sys, time
from pathlib import Path

label, steps = sys.argv[1], sys.argv[2:]
out, port = Path("/out"), int(os.environ.get("PORT", "8097"))
if "CONFIG" in os.environ:   # another model's service, as its config has it
    cfg = json.loads(Path(os.environ["CONFIG"]).read_text())
else:
    cfg = json.loads(Path("serve/sfnx-ds41.json").read_text())
    cfg["args"] = ["--native", os.environ["MODEL"], "--max-context", os.environ.get("FNX_MAX_CTX", "262144"), "--spec", "5", "--lookup", "15",
                   "--conversation-cache-mib", os.environ.get("CONV_CACHE_MIB", "6144"), "--batch", os.environ.get("BATCH", "6")]
    cfg.update(exe=str(Path("bin/sfnx").resolve()), tokenizer=str(Path("data/tokenizer-ds41").resolve()), cwd=str(Path.cwd()))
    cfg.pop("gpu", None)
    cfg.pop("env", None)   # the service's own settings would go over this run's, without a word
for x in os.environ.get("CFG", "").split():   # single keys of the service's config for this run: CFG="giveway_new_tokens=false giveway_times=2"
    k, v = x.split("=", 1)
    cfg[k] = json.loads(v)
cfg.pop("api_key", None)
cfg.update(log=str(out / f"{label}.engine.log"), port=port, host="127.0.0.1")
(out / f"{label}.config.json").write_text(json.dumps(cfg, indent=1))
(out / f"{label}.env").write_text("".join(f"{k}={v}\n" for k, v in sorted(os.environ.items()) if k.startswith(("FNX_", "CONV", "BATCH", "FRONT"))))


def say(line):
    print(line, flush=True)
    with open(out / "summary.txt", "a") as f: f.write(line + "\n")


t0, rc = time.monotonic(), 0
env = dict(os.environ, PYTHONPATH=f"/bench/site:{Path.cwd()}", PYTHONDONTWRITEBYTECODE="1")
server = subprocess.Popen([sys.executable, "front/server.py", "--engine", "sfnx", "--config", str(out / f"{label}.config.json"), "--no-api-key",
                           "--host", "127.0.0.1"], env=env, stdout=open(out / f"{label}.server.log", "w"), stderr=subprocess.STDOUT)
try:
    while True:
        if server.poll() is not None: raise SystemExit(f"{label}: the server ended with {server.returncode} before it was ready")
        if time.monotonic() - t0 > float(os.environ.get("SERVE_LIMIT", 900)): raise SystemExit(f"{label}: the server was not ready in time")
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=3); c.request("GET", "/health"); h = json.loads(c.getresponse().read()); c.close()
            if h.get("loaded"): break
        except (OSError, ValueError, http.client.HTTPException): pass
        time.sleep(1)
    if cpus := os.environ.get("FRONT_CPUS"):   # now, not at its start: the engine would have inherited them, and its CPU pool with it
        for tid in os.listdir(f"/proc/{server.pid}/task"): os.sched_setaffinity(int(tid), {int(c) for c in cpus.split(",")})
    say(f"{label} ready after {time.monotonic() - t0:.0f} s")
    (out / f"{label}.ready").touch()
    env = dict(env, SERVER_URL=f"http://127.0.0.1:{port}", SERVER_LOG=str(out / f"{label}.engine.log"))
    for i, step in enumerate(steps):
        if (out / "yield").exists():
            say(f"{label}: {len(steps) - i} steps not run: the cards are wanted")
            break
        limit, cmd = re.match(r"(?:(\d+):)?(.*)", step, re.S).groups()
        t1 = time.monotonic()
        with open(out / f"{label}.step{i}.out", "w") as f:
            try: code = subprocess.run(["bash", "-c", cmd], env=env, stdout=f, stderr=subprocess.STDOUT, timeout=float(limit or 1800)).returncode
            except subprocess.TimeoutExpired: code = "limit"
        say(f"{label} step {i} rc={code} {time.monotonic() - t1:.0f} s: {cmd[:120]}")
        rc = rc or int(code != 0)
        if server.poll() is not None: raise SystemExit(f"{label}: the server died ({server.returncode})")
finally:
    (out / f"{label}.ready").unlink(missing_ok=True)
    server.send_signal(signal.SIGTERM)
    try: server.wait(40)
    except subprocess.TimeoutExpired: server.kill(); server.wait()
sys.exit(rc)
