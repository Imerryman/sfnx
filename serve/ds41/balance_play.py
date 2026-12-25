"""Four recorded agents again and again with the replies they had, FNX_DS41_BALANCE off, on, on, off: python3 serve/ds41/balance_play.py LABEL OUT        (balance.sh starts the server and this)

serve/ds41/balance/sessions.json: each agent's messages, and with how many of them each of its turns was asked. A pass: the first turn of every agent, and once all are through, the clock starts: `counted` turns of each, one after the other, and then those behind
them until the last agent has its own. OUT/balance.now: 0 or 1, which the engine looks at whenever two windows begin. OUT/LABEL.turns.jsonl has every request, its phase the pass ("1 off"), OUT/LABEL.passes.jsonl when each agent was through and which part of the
engine's log is the pass's, from the clock's start to the last agent's end. balance_table.py makes the table. Exit 1: a request failed."""
import json, os, sys, threading, time, types
from pathlib import Path
sys.path.insert(0, "/bench")
import agent_bench as B

label, out, quick = sys.argv[1], Path(sys.argv[2]), bool(os.environ.get("REHEARSAL")) and not os.environ.get("ALL")
d = json.loads((Path(__file__).parent / "balance/sessions.json").read_text()); who, counted = d["who"], 3 if quick else d["counted"]
args = types.SimpleNamespace(url=os.environ["SERVER_URL"], out=str(out), label=label, model=None, think="high", most=1000, temp=0.6, top_p=0.95, limit=600.0, even=True, large=False)
c, bad = B.Client(args), []


def turn(n, i, phase):
    t = who[n]["turns"][i]
    row = c.ask(n, who[n]["messages"][:t["k"]], who[n]["tools"], t["seed"], phase)[0]
    if "error" in row: bad.append((n, i, row["error"]))
    elif not quick and (row["n"], row["prompt"]) != (t["n"], t["prompt"]): bad.append((n, i, f"{row['n']} words of {t['n']}, a prompt of {row['prompt']} tokens of {t['prompt']}"))
    return row


def pass_(k, on):
    phase = f"{k} {'on' if on else 'off'}"; (out / "balance.now").write_text("01"[on])
    ts = [threading.Thread(target=turn, args=(n, 0, phase + " first")) for n in who]
    for t in ts: t.start()
    for t in ts: t.join()
    if bad: return
    size = lambda: (out / f"{label}.engine.log").stat().st_size if (out / f"{label}.engine.log").exists() else 0
    left, lock, log, clock, took = [len(who)], threading.Lock(), [size()], time.monotonic(), {}

    def go(n):
        for i in range(1, len(who[n]["turns"])):
            if bad or left[0] == 0: return
            turn(n, i, phase + ("" if i <= counted else " behind"))
            if i == counted:
                with lock:
                    left[0] -= 1; took[n] = time.monotonic() - clock
                    if left[0] == 0: log.append(size())
    ts = [threading.Thread(target=go, args=(n,)) for n in who]
    for t in ts: t.start()
    for t in ts: t.join()
    line = f"{label} pass {phase}: " + ("; ".join(f"{n} {counted} turns in {took[n]:.2f} s" for n in sorted(took)) + f"; {sum(3600 * counted / x for x in took.values()):.1f} turns an hour" if len(took) == len(who) else f"not whole {bad[:1]}")
    print(line, flush=True)
    with open(out / "summary.txt", "a") as f: f.write(line[:600] + "\n")
    with open(out / f"{label}.passes.jsonl", "a") as f: f.write(json.dumps(dict(k=k, on=on, took=took, counted=counted, log=log)) + "\n")


for k, on in enumerate((False, True, True, False), 1):
    if not bad: pass_(k, on)
if bad: print("FAILED:", *bad[:5], sep="\n  ", flush=True)
sys.exit(bool(bad))
