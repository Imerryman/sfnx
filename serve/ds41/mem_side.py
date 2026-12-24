"""The memory of a served engine and its box, every second, beside a run: python3 mem_side.py OUT CONTAINER (hour_side.sh). OUT/mem.jsonl: what is there now (MiB: the container's own memory, file pages, shared, kernel; the box's free by socket and available; the engine's private memory) and what
happened since the line before (major page faults, the container's reclaim inside its own faults, how often at its limit, milliseconds everybody or somebody waited for memory; the box's own reclaim, in the background and in somebody's way). It only reads; it ends with the container."""
import json, re, subprocess, sys, time
from pathlib import Path

out, name = Path(sys.argv[1]), sys.argv[2]


def words(path): return {f[0]: int(f[1]) for l in Path(path).read_text().splitlines() if len(f := l.split()) == 2 and f[1].lstrip("-").isdigit()}
def waited(path): return {l.split()[0]: int(l.rsplit("total=", 1)[1]) for l in Path(path).read_text().splitlines()}


def group():
    for _ in range(120):
        r = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", name], capture_output=True, text=True)
        if r.returncode == 0 and (g := Path(f"/sys/fs/cgroup/system.slice/docker-{r.stdout.strip()}.scope")).is_dir(): return g
        time.sleep(1)


def engine(g):   # the largest process in the container
    best = {}
    for p in (g / "cgroup.procs").read_text().split():
        try: s = {k: int(v) for k, v in re.findall(r"^(VmData|RssAnon):\s+(\d+) kB", Path(f"/proc/{p}/status").read_text(), re.M)}
        except OSError: continue
        if s.get("RssAnon", 0) > best.get("RssAnon", 0): best = s
    return best


def main():
    g, last, e, k = group(), None, {}, 0
    if not g: return print("no such container's memory")
    with open(out / "mem.jsonl", "a", buffering=1) as f:
        while g.is_dir():
            try:
                m, v, ev, psi = words(g / "memory.stat"), words("/proc/vmstat"), words(g / "memory.events"), waited(g / "memory.pressure")
                free = [int(x) // 1024 for x in re.findall(r"MemFree:\s+(\d+)", "".join(p.read_text() for p in sorted(Path("/sys/devices/system/node").glob("node[0-9]*/meminfo"))))]; avail = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 1024
                if k % 10 == 0: e = engine(g)
            except (OSError, ValueError, TypeError): break
            now = dict(majfault=m.get("pgmajfault", 0), own_reclaim=m.get("pgscan_direct", 0), at_limit=ev.get("max", 0), full=psi.get("full", 0), some=psi.get("some", 0), box_majfault=v.get("pgmajfault", 0), box_background=v.get("pgscan_kswapd", 0), box_direct=v.get("pgscan_direct", 0), box_stalls=sum(n for x, n in v.items() if x.startswith("allocstall")), compact=v.get("compact_stall", 0))
            if last: f.write(json.dumps(dict(t=round(time.time(), 2), **{x: m.get(x, 0) >> 20 for x in ("anon", "file", "shmem", "kernel")}, free=free, avail=avail, data=e.get("VmData", 0) >> 10, rss_anon=e.get("RssAnon", 0) >> 10, **{x: now[x] - last[x] for x in now if x not in ("full", "some")}, full_ms=(now["full"] - last["full"]) // 1000, some_ms=(now["some"] - last["some"]) // 1000)) + "\n")
            last, k = now, k + 1
            time.sleep(max(0.0, 1 - time.time() % 1))


if __name__ == "__main__": main()
