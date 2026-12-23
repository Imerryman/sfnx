#!/usr/bin/env python3
"""What a served run does, written down from the outside while it goes (docs/ds41-bench.md says what each field is):

    poly_record.py host OUT CONTAINER      on the box, beside hold.sh's run: starts the other half in the container, then OUT/rec/host.jsonl: cores, memory by socket,
                                           the containers' CPU time, which exercises' tests are running; ends with the container
    poly_record.py in DIR                  inside: DIR/live.jsonl, what every busy slot has read and written, once a second; DIR/requests.jsonl, every finished request as
                                           the server has it, once; DIR/texts.jsonl, its prompt, thinking and answer (the server forgets all but the last 100);
                                           DIR/log.jsonl, each new line of the engine's and the server's logs with the time it came

Reading only. It keeps to the core the tests run on."""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path


def inside(d):
    get = lambda p: json.load(urllib.request.urlopen("http://127.0.0.1:8097" + p, timeout=15))
    put = lambda f, x: print(json.dumps(x, separators=(",", ":")), file=files[f], flush=True)
    files = {f: open(d / f"{f}.jsonl", "a", buffering=1 << 16) for f in ("live", "requests", "texts", "log")}
    seen = {json.loads(l)["id"] for l in open(d / "requests.jsonl")} if (d / "requests.jsonl").stat().st_size else set()
    state = json.loads((d / "at.json").read_text()) if (d / "at.json").exists() else {}   # how far each log has been read
    n, failed, last, late = 0, 0, None, not state   # (lines from before it started have no time: null)
    answered = False
    while failed < (60 if answered else 1800):   # (a minute without an answer: the server is gone; before its first one it loads)
        t = time.time()
        try: m = get("/metrics"); failed, answered = 0, True
        except (OSError, ValueError): m = None; failed += 1
        if m:
            live = m.get("live") or {}
            now = [[s["slot"], s["state"], s.get("request_id"), s.get("prompt_tokens"), s.get("prompt_read"), s.get("reused"), s.get("read_ms"), s.get("generated")] for s in live.get("slots") or [] if s["state"] != "idle"]
            if now or last: put("live", dict(t=round(t, 2), queued=live.get("queued"), slots=now))   # one empty line where the work ends
            last = now
            if n % 10 == 0: put("live", dict(t=round(t, 2), totals=m.get("totals"), cache=m.get("conversation_cache"), hardware=m.get("hardware")))
            if any(r.get("id") not in seen and r.get("record") not in seen for r in m.get("requests") or []):
                for r in get("/api/requests")["requests"]:
                    if r["id"] in seen or r["state"] in ("generating", "queued", "loading"): continue
                    try: r = get("/api/requests?id=" + r["id"])
                    except (OSError, ValueError): continue
                    seen.add(r["id"]); seen.add((r.get("engine") or {}).get("id"))
                    put("texts", {k: r.get(k) for k in ("id", "input", "reasoning", "output")})
                    put("requests", {k: v for k, v in r.items() if k not in ("input", "reasoning", "output", "response")})
        for f in sorted(d.parent.glob("*.engine.log")) + sorted(d.parent.glob("*.server.log")):
            at = state.get(f.name, 0)
            with open(f, "rb") as h: h.seek(at); new = h.read(1 << 22)
            new = new[:new.rfind(b"\n") + 1]
            if not new: continue
            state[f.name] = at + len(new)
            for l in new.decode(errors="replace").splitlines():   # the server's running count is in live.jsonl
                if not re.match(r"\[sfnx\] (thinking|answering|reading the prompt): ", l): put("log", dict(t=None if late else round(t, 2), of=f.name.split(".")[-2], l=l))
            (d / "at.json").write_text(json.dumps(state))
        n += 1; late = False
        time.sleep(max(.05, 1 - (time.time() - t)))


def host(out, name):
    rec = out / "rec"; rec.mkdir(exist_ok=True)
    up = lambda: subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True).stdout.strip() == "true"
    for _ in range(60):
        if up(): break
        time.sleep(1)
    (rec / "poly_record.py").write_text(Path(__file__).read_text())
    subprocess.run(["docker", "exec", "-d", name, "nice", "-n", "5", "taskset", "-c", "35,71", "python3", "/out/rec/poly_record.py", "in", "/out/rec"], check=True)
    groups = dict(pool0=range(0, 17), pool1=range(18, 35), spare0=(17, 53), tests=(35, 71), siblings0=range(36, 53), siblings1=range(54, 71))
    def cpu():
        r = {}
        for l in open("/proc/stat"):
            if re.match(r"cpu\d", l): f = l.split(); v = list(map(int, f[1:])); r[int(f[0][3:])] = (sum(v[:8]) - v[3] - v[4], sum(v[:8]))
        return r
    def cgroup(c):   # its CPU seconds so far, and its processes
        try:
            i = ids.get(c) or subprocess.run(["docker", "inspect", "-f", "{{.Id}}", c], capture_output=True, text=True).stdout.strip()
            p = next(iter(Path("/sys/fs/cgroup").glob(f"**/docker-{i}.scope")), None) if i else None
            if not p: ids.pop(c, None); return None, []
            ids[c] = i
            return int(re.search(r"usage_usec (\d+)", (p / "cpu.stat").read_text())[1]) / 1e6, (p / "cgroup.procs").read_text().split()
        except (OSError, TypeError): ids.pop(c, None); return None, []
    ids, was, t0 = {}, cpu(), time.time()
    with open(rec / "host.jsonl", "a") as f:
        while up():
            for i in range(5):   # every 2 s: whose tests are running, by the folder a compiler, a test program or a shell of theirs works in
                testing = set()
                _, pids = cgroup("ds41-polyglot")
                for p in pids:
                    try: w = os.readlink(f"/proc/{p}/cwd")
                    except OSError: continue
                    if m := re.search(r"/(\w+)/exercises/practice/([\w-]+)", w): testing.add(f"{m[1]}/{m[2]}")
                print(json.dumps(dict(t=round(time.time(), 1), testing=sorted(testing))), file=f) if testing else None
                time.sleep(2)
            now, t = cpu(), time.time()
            busy = {g: round(sum(now[c][0] - was[c][0] for c in cs) / max(1, sum(now[c][1] - was[c][1] for c in cs)), 3) for g, cs in groups.items()}
            mem = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.startswith(("MemAvailable", "MemFree", "Cached", "Dirty"))}
            nodes = [int(re.search(r"MemFree:\s+(\d+)", Path(f"/sys/devices/system/node/node{i}/meminfo").read_text())[1]) >> 10 for i in (0, 1)]
            print(json.dumps(dict(t=round(t, 1), secs=round(t - t0, 1), busy=busy, mem_mib=mem, free_mib_by_socket=nodes, load=os.getloadavg()[0], engine_cpu_s=cgroup(name)[0], tests_cpu_s=cgroup("ds41-polyglot")[0])), file=f, flush=True)
            was, t0 = now, t


if __name__ == "__main__":
    if sys.argv[1] == "in": inside(Path(sys.argv[2]))
    else: host(Path(sys.argv[2]).resolve(), sys.argv[3])
