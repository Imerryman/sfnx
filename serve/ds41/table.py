"""The lab's arms side by side: python3 table.py RUNDIR NAME... (lib.sh's `lab NAME`, so RUNDIR/NAME.log and .err).

A row a prompt an arm: tok/s, ms a window and its verify and drafting, tokens a window, seconds to read the prompt, and the first token
that differs from the first run of the same prompt. With FNX_DS41_PHASE_TIMING=1 also, without a profiler: the host's submission, each
stage's span and the CPU's experts and microseconds an expert over the whole request. The first arm of a process pays for cold Engram
pages; compare with the same settings run later."""
import re
import sys
from pathlib import Path

d, first = Path(sys.argv[1]), {}


def num(p, s, c=float):
    m = re.search(p, s)
    return c(m.group(1)) if m else None


def fields(line):
    return dict(x.split("=", 1) for x in line.split() if "=" in x)


for name in sys.argv[2:]:
    env, rows, cur = {}, [], None
    for line in open(d / f"{name}.log", errors="replace"):
        if line.startswith("lanes_decode set "):
            k, v = line.split()[2].split("=", 1)
            env[k] = v
        elif re.match(r"lanes_decode \S+ \(\d+ lanes\): prompts read", line):
            cur = dict(arm=" ".join(re.sub("^FNX_(DS41_)?", "", k) + "=" + v for k, v in env.items() if v not in ("", "0")) or "as loaded",
                       prompt=re.sub(r".*/|\.bin|ds41_", "", line.split()[1]), read=num(r"prompts read in ([\d.]+)", line),
                       tps=num(r"overall \d+ tokens, ([\d.]+) tok/s", line), ms=num(r"windows, ([\d.]+) ms a window \(verify", line),
                       verify=num(r"\(verify ([\d.]+)\)", line), tpw=num(r"([\d.]+) tokens a lane a window", line), draft=None, same="")
            rows.append(cur)
        elif "every lane in, a window" in line and cur:
            cur["draft"] = num(r"drafting ([\d.]+) ms", line)
        elif line.startswith("lanes_decode ids") and cur:
            ids = line.split(":")[1].split()
            ref = first.setdefault(cur["prompt"], ids)
            cur["same"] = "first" if ref is ids else next((f"to {i}" for i, (a, b) in enumerate(zip(ref, ids)) if a != b), "all")
    err = [l for l in open(d / f"{name}.err", errors="replace")] if (d / f"{name}.err").exists() else []
    host = [fields(l) for l in err if l.startswith("ds41_verify_host_v1") and "graph=hit" in l]
    pool = [fields(l) for l in err if l.startswith("ds41_cpu_pool_v1")]
    last = None
    print(f"## {name}")
    for i, r in enumerate(rows):
        if r["arm"] != last:
            last = r["arm"]
            print(f"# {last}\n   {'prompt':12s} {'tok/s':>6s} {'ms/win':>7s} {'verify':>7s} {'draft':>6s} {'tok/win':>7s} {'read s':>7s} {'same':>7s} {'submit':>7s} {'CPU exp.':>8s} {'us each':>7s}")
        extra = ""
        if len(host) == len(pool) == len(rows):
            w, e = float(host[i]["windows"]) or 1, float(pool[i]["cold_entries"]) or 1
            extra = f" {float(host[i]['submit_us']) / w / 1e3:7.2f} {e:8.0f} {float(pool[i]['mailbox_us']) / e:7.0f}"
        print(f"   {r['prompt']:12s} {r['tps'] or 0:6.1f} {r['ms'] or 0:7.2f} {r['verify'] or 0:7.2f} {r['draft'] or 0:6.2f} {r['tpw'] or 0:7.2f} {r['read'] or 0:7.1f} {r['same']:>7s}{extra}")
    print("# means by arm\n   prompts  ms/win  tok/s  read s  arm")
    arms = []
    for r in rows:
        if not arms or arms[-1][0] != r["arm"]:
            arms.append((r["arm"], []))
        arms[-1][1].append(r)
    for arm, rs in arms:   # (compare arms of the same prompts; an arm that comes twice shows how far the numbers wander)
        mean = lambda k: sum(r[k] or 0 for r in rs) / len(rs)
        print(f"   {len(rs):7d} {mean('ms'):7.2f} {mean('tps'):6.1f} {sum(r['read'] or 0 for r in rs):7.1f}  {arm}")
