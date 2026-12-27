#!/usr/bin/env python3
"""What a served run does, written down from the outside while it goes (see docs/ds41-polyglot.md for the report tables):

    poly_record.py host OUT CONTAINER      on the box, beside hold.sh's run: starts the other half in the container, then OUT/rec/host.jsonl: cores, memory by socket,
                                           the containers' CPU time, which exercises' tests are running; ends with the container
    poly_record.py in DIR                  inside: DIR/live.jsonl, what every busy slot has read and written, once a second; DIR/requests.jsonl, every finished request as
                                           the server has it, once; DIR/texts.jsonl, its prompt, thinking and answer (the server forgets all but the last 100);
                                           NO_TEXT=1: none of that, figures only, for somebody else's requests;
                                           DIR/log.jsonl, each new line of the engine's and the server's logs with the time it came
    poly_record.py cards OUT CONTAINER     on the box, started by the first: OUT/rec/cards.jsonl, every 10 s a V100's index, why its clock is held back (NVML's bits; 0: nothing), how much
                                           of the time its memory was used, link generation and width, memory clock, and MB/s it received and sent over PCIe
    poly_record.py settings OUT POLYDIR    on the box: OUT/rec/settings.json, what the run was made with: POLY_COMMIT (from the caller: a build does not say), programs, model files
                                           with their sizes, settings, sampling, client, exercises, cards, driver

Reading only. It keeps to the core the tests run on."""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path


def inside(d):
    get = lambda p: json.load(urllib.request.urlopen("http://127.0.0.1:8097" + p, timeout=15))
    put = lambda f, x: print(json.dumps(x, separators=(",", ":")), file=files[f], flush=True)
    files = {f: open(d / f"{f}.jsonl", "a", buffering=1 << 16) for f in ("live", "requests", "texts", "log")}
    seen = {json.loads(l)["id"] for l in open(d / "requests.jsonl")} if (d / "requests.jsonl").stat().st_size else set()
    state = json.loads((d / "at.json").read_text()) if (d / "at.json").exists() else {}   # how far each log has been read
    (d / "clock.json").write_text(json.dumps(dict(wall_minus_monotonic=round(time.time() - time.monotonic(), 3))))   # the engine's busy log goes by the other clock
    n, failed, last, late = 0, 0, None, not state   # (lines from before it started have no time: null)
    answered = False
    while failed < (60 if answered else 1800):   # (a minute without an answer: the server is gone; before its first one it loads)
        t = time.time()
        try: m = get("/metrics"); failed, answered = 0, True
        except (OSError, ValueError): m = None; failed += 1
        if m:
            live = m.get("live") or {}
            now = [[s["slot"], s["state"], s.get("request_id"), s.get("prompt_tokens"), s.get("prompt_read"), s.get("reused"), s.get("read_ms"), s.get("generated")] for s in live.get("slots") or [] if s["state"] != "idle"]
            held = sum(s.get("held_tokens") or 0 for s in live.get("slots") or [] if s["state"] == "idle")   # what idle slots keep of the K/V store
            if now or last: put("live", dict(t=round(t, 2), queued=live.get("queued"), slots=now, held=held))   # one empty line where the work ends
            last = now
            if n % 10 == 0: put("live", dict(t=round(t, 2), totals=m.get("totals"), cache=m.get("conversation_cache"), hardware=m.get("hardware")))
            if any(r.get("id") not in seen and r.get("record") not in seen for r in m.get("requests") or []):
                for r in get("/api/requests")["requests"]:
                    if r["id"] in seen or r["state"] in ("generating", "queued", "loading"): continue
                    try: r = get("/api/requests?id=" + r["id"])
                    except (OSError, ValueError): continue
                    seen.add(r["id"]); seen.add((r.get("engine") or {}).get("id"))
                    if not os.environ.get("NO_TEXT"): put("texts", {k: r.get(k) for k in ("id", "input", "reasoning", "output")})
                    put("requests", {k: v for k, v in r.items() if k not in ("input", "reasoning", "output", "response")})
        for f in sorted(d.parent.glob("*.engine.log")) + sorted(d.parent.glob("*.server.log")):
            at = state.get(f.name, 0)
            with open(f, "rb") as h: h.seek(at); new = h.read(1 << 22)
            new = new[:new.rfind(b"\n") + 1]
            if not new: continue
            state[f.name] = at + len(new)
            for l in new.decode(errors="replace").splitlines():   # the server's running count is in live.jsonl, FNX_BATCH_TRACE's line a window stays in the engine's log
                if not re.match(r"\[sfnx\] (thinking|answering|reading the prompt): |batch plan:", l): put("log", dict(t=None if late else round(t, 2), of=f.name.split(".")[-2], l=l))
            (d / "at.json").write_text(json.dumps(state))
        n += 1; late = False
        time.sleep(max(.05, 1 - (time.time() - t)))


def running(name): return subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True).stdout.strip() == "true"


def cards(out, name):
    ask = lambda *a: subprocess.run(["nvidia-smi", *a], capture_output=True, text=True, timeout=30).stdout.splitlines()
    with open(out / "rec/cards.jsonl", "a") as f:
        while running(name):
            t = time.time()
            try:
                link = {l.split()[0]: list(map(int, l.split()[1:3])) for l in ask("dmon", "-s", "t", "-c", "1") if re.match(r"\s*\d+\s+\d+\s+\d+\s*$", l)}
                rows = [l.split(", ") for l in ask("--query-gpu=index,name,clocks_event_reasons.active,utilization.memory,pcie.link.gen.gpucurrent,pcie.link.width.current,clocks.mem", "--format=csv,noheader,nounits")]
                print(json.dumps(dict(t=round(t, 1), cards=[[int(r[0]), int(r[2], 16), *map(int, r[3:]), *link.get(r[0], [None, None])] for r in rows if "V100" in r[1]])), file=f, flush=True)
            except (subprocess.TimeoutExpired, ValueError, IndexError): pass   # (this reading is missing)
            time.sleep(max(1, 10 - (time.time() - t)))


def host(out, name):
    rec = out / "rec"; rec.mkdir(exist_ok=True)
    up = lambda: running(name)
    for _ in range(60):
        if up(): break
        time.sleep(1)
    subprocess.Popen([sys.executable, __file__, "cards", str(out), name], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    (rec / "poly_record.py").write_text(Path(__file__).read_text())
    subprocess.run(["docker", "exec", "-d", "-e", "NO_TEXT=" + os.environ.get("NO_TEXT", ""), name, "nice", "-n", "5", "taskset", "-c", os.environ.get("POLY_CPUS", "35,71"), "python3", "/out/rec/poly_record.py", "in", "/out/rec"], check=True)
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
                _, pids = cgroup(os.environ.get("POLY_CONTAINER", "ds41-polyglot"))
                for p in pids:
                    try: w = os.readlink(f"/proc/{p}/cwd")
                    except OSError: continue
                    if m := re.search(r"/(\w+)/exercises/practice/([\w-]+)", w): testing.add(f"{m[1]}/{m[2]}")
                print(json.dumps(dict(t=round(time.time(), 1), testing=sorted(testing))), file=f) if testing else None
                time.sleep(2)
            now, t = cpu(), time.time()
            busy = {g: round(sum(now[c][0] - was[c][0] for c in cs if c in now and c in was) / max(1, sum(now[c][1] - was[c][1] for c in cs if c in now and c in was)), 3) for g, cs in groups.items()}
            mem = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.startswith(("MemAvailable", "MemFree", "Cached", "Dirty"))}
            nodes = [int(re.search(r"MemFree:\s+(\d+)", Path(f"/sys/devices/system/node/node{i}/meminfo").read_text())[1]) >> 10 for i in (0, 1)]
            print(json.dumps(dict(t=round(t, 1), secs=round(t - t0, 1), busy=busy, mem_mib=mem, free_mib_by_socket=nodes, load=os.getloadavg()[0], engine_cpu_s=cgroup(name)[0], tests_cpu_s=cgroup(os.environ.get("POLY_CONTAINER", "ds41-polyglot"))[0])), file=f, flush=True)
            was, t0 = now, t


def settings(out, poly):
    say = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
    read = lambda f: Path(f).read_text() if Path(f).exists() else ""
    name, build, limit, given = (read(out / "args.txt").split("\n") + [""] * 4)[:4]
    cfg = {f.name.split(".")[0]: json.loads(f.read_text()) for f in sorted(out.glob("*.config.json"))}
    env = {k: v for f in sorted(out.glob("*.env")) for k, v in (l.split("=", 1) for l in f.read_text().splitlines() if "=" in l)}
    flat = json.dumps([cfg, env])
    models = {}
    for f in sorted(set(re.findall(r"/mnt/[^\s\",]+\.gguf|/home/[^\s\",]*mtp[^\s\",]*", flat))):
        shards = sorted(Path(f).parent.glob(re.sub(r"-\d{5}-of-", "-*-of-", Path(f).name))) if Path(f).is_file() else sorted(p for p in Path(f).rglob("*") if p.is_file())
        for x in shards or [Path(f)]: models[str(x)] = x.stat().st_size if x.exists() else None
    orders = [l for l in read(poly / "order.txt").splitlines() if l.strip()]
    cards = [dict(zip(("index", "name", "memory_mib", "bus", "power_limit_w", "ecc", "driver"), l.split(", "))) for l in say("nvidia-smi", "--query-gpu=index,name,memory.total,pci.bus_id,power.limit,ecc.mode.current,driver_version", "--format=csv,noheader,nounits").splitlines()]
    r = dict(run=out.name, name=name, build=Path(build).name, commit=os.environ.get("POLY_COMMIT"), given=given, limit_s=limit,
             programs={l.split()[1]: l.split()[0] for l in read(out / "bin.sha256").splitlines() if re.search(r"bin/sfnx\w*$", l)}, model_files=models, settings=env, config=cfg,
             client=dict(worker_sha256=say("sha256sum", str(Path(__file__).with_name("polyglot_worker.py"))).split(" ")[0], branch_commit=os.environ.get("POLY_CLIENT"), changes="request limit an hour, two test runs at a time, Aider's lint step off for C++ alone (it parses .h files as C), its summaries of the chat history off (it never uses them)",
                         image="aider-polyglot:5dc9490", image_id=say("docker", "inspect", "-f", "{{.Id}}", "aider-polyglot:5dc9490"), aider_commit="5dc9490", edit_format="diff", tries=2, test_limit_s=180, tests_at_once=2,
                         test_cpus=os.environ.get("POLY_CPUS", "35,71"), workers=os.environ.get("WORKERS"), runs=os.environ.get("POLY_RUNS", "ds41:high:"), model_settings=read(poly / "model-settings.yml")),
             exercises=dict(count=len(orders), order_sha256=say("sha256sum", str(poly / "order.txt")).split(" ")[0], order=orders),
             box=dict(cards=[c for c in cards if "V100" in c["name"]], cpu=re.search(r"model name\s*: (.*)", read("/proc/cpuinfo"))[1], threads=os.cpu_count(), ram_mib=int(re.search(r"MemTotal:\s+(\d+)", read("/proc/meminfo"))[1]) >> 10,
                      kernel=os.uname().release, docker=say("docker", "version", "-f", "{{.Server.Version}}"), engine_image=say("docker", "inspect", "-f", "{{.Id}}", "sfnx-run:cuda12.9.1")), client_since=round(time.time(), 1), written=time.strftime("%F %T", time.gmtime()))
    (out / "rec").mkdir(exist_ok=True)
    (out / "rec/settings.json").write_text(json.dumps(r, indent=1).replace(str(Path.home()), "~"))


if __name__ == "__main__":
    if sys.argv[1] == "in": inside(Path(sys.argv[2]))
    elif sys.argv[1] == "cards": cards(Path(sys.argv[2]).resolve(), sys.argv[3])
    elif sys.argv[1] == "settings": settings(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
    else: host(Path(sys.argv[2]).resolve(), sys.argv[3])
