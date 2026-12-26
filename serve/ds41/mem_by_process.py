"""Who in a served container holds which kind of memory, every ten seconds, beside a run: python3 mem_by_process.py OUT CONTAINER. OUT/mem-process.jsonl, a line a look, MiB: the whole container (own: anon, shared, file pages, unevictable: what is locked, kernel) and each process over 50 MiB with its name: own (RssAnon), shared (RssShmem), file (RssFile),
locked (VmLck), pinned (VmPin), the largest so far (VmHWM). python3 mem_by_process.py show RUN: a table, a row every two minutes, with how many conversations had begun by then and how many tokens they held. It only reads; it ends with the container."""
import json, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(1, str(Path.home() / "sfnx-test/ds41-bench/serve"))
KINDS = dict(RssAnon="own", RssShmem="shared", RssFile="file", VmLck="locked", VmPin="pinned", VmHWM="most")


def look(g):
    from mem_side import words
    m = words(g / "memory.stat"); P = []
    for p in (g / "cgroup.procs").read_text().split():
        try: s = Path(f"/proc/{p}/status").read_text(); name = Path(f"/proc/{p}/comm").read_text().strip()
        except OSError: continue
        x = {KINDS[k]: int(v) >> 10 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", s, re.M) if k in KINDS}
        if x.get("own", 0) + x.get("shared", 0) + x.get("file", 0) > 50: P.append(dict(name=name, pid=int(p), **x))
    return dict(t=round(time.time(), 1), own=m["anon"] >> 20, shared=m["shmem"] >> 20, file=(m["file"] - m["shmem"]) >> 20, unevictable=m.get("unevictable", 0) >> 20, kernel=m.get("kernel", 0) >> 20, procs=sorted(P, key=lambda x: -x.get("own", 0) - x.get("shared", 0)))


def record(out, name):
    import mem_side; mem_side.name = name; g = mem_side.group()
    if not g: return print("no such container's memory")
    with open(Path(out) / "mem-process.jsonl", "a", buffering=1) as f:
        while g.is_dir():
            try: f.write(json.dumps(look(g)) + "\n")
            except (OSError, ValueError, KeyError): break
            time.sleep(10)


def show(run, every=120):
    run = Path(run); M = [json.loads(l) for l in open(run / "mem-process.jsonl")]; T = sorted((json.loads(l) for f in run.glob("*.turns.jsonl") for l in open(f)), key=lambda t: t["at"]); names = list(dict.fromkeys(p["name"] for m in M for p in m["procs"] if p.get("own", 0) + p.get("shared", 0) > 500)); t0, due = M[0]["t"], 0
    print("| Minute | Conversations, tokens | Container: own | shared | file | locked | " + " | ".join(f"{n}: own, shared, locked" for n in names) + " |\n" + "|---" * (6 + len(names)) + "|")
    for m in M:
        if m["t"] - t0 < due and m is not M[-1]: continue
        due = m["t"] - t0 + every; held = {}
        for t in T:
            if t["at"] <= m["t"] and "error" not in t: held[t["who"]] = t["prompt"] + t["n"]
        by = {}
        for p in m["procs"]: by.setdefault(p["name"], p)
        print(f"| {(m['t'] - t0) / 60:.0f} | {len(held)}, {sum(held.values()):,} | {m['own']:,} | {m['shared']:,} | {m['file']:,} | {m['unevictable']:,} | " + " | ".join(", ".join(f"{by[n].get(k, 0):,}" for k in ("own", "shared", "locked")) if n in by else "-" for n in names) + " |")


if __name__ == "__main__": show(sys.argv[2]) if sys.argv[1] == "show" else record(sys.argv[1], sys.argv[2])
