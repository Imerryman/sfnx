"""One line about an engine that ended: python3 crash_note.py RUN_DIR LABEL N -> when, why (the engine's last words), and what each card had free just
before, by hold.sh's gpu.csv: at the load's end, at its lowest, and in the last reading. polyglot_side.sh keeps these lines in crashes.log."""
import re, subprocess, sys, time
from pathlib import Path

d, label, n = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
total = {l.split(",")[0].strip(): int(l.split(",")[1]) - int(l.split(",")[2]) for l in subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.reserved", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.splitlines()}
cards = {}
for l in (d / "gpu.csv").read_text().splitlines()[1:]:
    x = l.split(",")
    if len(x) == 7 and x[5].isdigit(): cards.setdefault(x[1], []).append(int(x[5]))
free = {}
for c, used in cards.items():
    end = len(used)
    while end and used[end - 1] < 1000: end -= 1   # the engine is gone from there on, or is being loaded again
    start = end
    while start and used[start - 1] >= 1000: start -= 1
    life = used[start:end]
    if life: free[c] = (total[c] - max(life), total[c] - life[-1])
log = (d / f"{label}.engine.log").read_text(errors="replace").splitlines()
why = [l for l in log if re.search(r"failed:|terminate|what\(\)|out of memory|error|abort", l, re.I)]
graphs = [m[0] for l in log if (m := re.search(r"graph captures so far [^;]*?draft", l))]
print(f"{time.strftime('%F %T', time.gmtime())} {d.name} crash {n}: {(why or ['no last words'])[-1][:200]} | free MiB, lowest/last: "
      + ", ".join(f"card {c} {a}/{b}" for c, (a, b) in sorted(free.items())) + f" | {(graphs or ['no captures counted'])[-1]}", flush=True)
