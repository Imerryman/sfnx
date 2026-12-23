#!/usr/bin/env python3
"""window_check.py list N RUN...          the arms and runs that window.sh asks for, a line each
window_check.py OUT NAME N RUN...      did they happen as asked? OUT/NAME.log and .err, FNX_BDECODE_TIMES=1 (N, the tokens a stream, is same_tokens.py's to check)

For every run: the settings its Engine really had (its own line in the .err), how many groups of streams took turns, how many rows each window had, and whether a window had to record its
graph (they are recorded before the first request, and every window has to find its own). Exit 1 when a run is missing or was another than asked for, a window recorded a graph or none
says how many, a run with new settings has none with today's before it to be held to, its windows have other rows than that one's, or a number of rows from 1 to 16 came up in no window,
once with today's settings and once with all that the lab has. (same_tokens.py compares the tokens, window.sh the scores.)"""
import collections
import re
import sys

SETTINGS = "RING ROUTER16 SMALL_CODE MERGE ENGRAM_SHARE SHARE SCORE_SHARE SUM_HALVES".split()
short = lambda run: "scores" if run.startswith("logits=") else re.sub(r"[^,>]*/|\.bin(?=[,>]|$)", "", run)


def asked(runs):
    """[(run, what is set by then)]"""
    env, out = {}, []
    for a in runs:
        if a[0] == "@": env = {**env, a[1:].split("=", 1)[0]: a.split("=", 1)[1]}
        else: out.append((a, env))
    return out


def arm(env):
    on = [s for s in SETTINGS if env.get("FNX_DS41_" + s) == ("3" if s == "RING" else "1")]
    more = [f"{k.replace('FNX_', '').replace('DS41_', '')}={v}" for k, v in sorted(env.items())
            if v and k not in {"FNX_DS41_" + s for s in SETTINGS} | {"FNX_DS41_WINDOW_FAST"} and (k, v) not in {("FNX_PIPE_GROUPS", "1"), ("FNX_BDECODE_TEMP", "0")}]
    return frozenset(on), more


def told(on): return "today's" if not on else "all" if len(on) == len(SETTINGS) else "all but " + ", ".join(s for s in SETTINGS if s not in on) if len(on) >= 5 else ", ".join(s for s in SETTINGS if s in on)


def main():
    if sys.argv[1] == "list":
        for i, (run, env) in enumerate(asked(sys.argv[3:]), 1): print(f"{i:3d}  {short(run):28s} {told(arm(env)[0])}{''.join('; ' + m for m in arm(env)[1])}")
        return 0
    out, name, want = sys.argv[1], sys.argv[2], asked(sys.argv[4:])
    wrong, runs, had, late, fault, asked_after = [], [], [], 0, None, []   # late: the run behind them all that has to fail (FNX_DS41_LATE_CARD), whose Engine speaks, too: of itself, and of the fault
    for line in open(f"{out}/{name}.err", errors="replace"):
        if m := re.match(r"ds41 window settings: (.*); ring (\d)", line): had.append((frozenset(x.replace("FNX_DS41_", "") for x in m[1].split(", ") if x != "none"), int(m[2])))
        elif m := re.match(r"ds41 fault: window \d+: the cards' error words([ \d]+); when the (\d+) behind it are through([ \d]+)", line): fault = [int(x) for x in m[1].split()], int(m[2]), [int(x) for x in m[3].split()]
        elif m := re.match(r"ds41 fault: asked after it: (.*)", line): asked_after = m[1].split("; ")
    for line in open(f"{out}/{name}.log", errors="replace"):
        if line.startswith("lanes_decode set FNX_DS41_LATE_CARD="): late = 1
        elif line.startswith("lanes_decode logits "): runs.append(dict(run="logits=", rows=[]))
        elif m := re.match(r"lanes_decode (\S+) \(\d+ lanes(?:, (\d+) groups interleaved)?\): prompts read", line): runs.append(dict(run=m[1], groups=int(m[2] or 1), rows=[], new=None, plain=0))
        elif not runs or "new" not in runs[-1]: continue
        elif m := re.match(r"lanes_decode times \S+?:( .*)", line): runs[-1]["rows"] = [int(x.split(":")[0]) for x in m[1].split()]
        elif m := re.match(r"lanes_decode \S+ \(\d+ lanes, \d+ groups?\): (\d+) graphs captured", line): runs[-1]["new"] = int(m[1])
        elif m := re.match(r"lanes_decode \S+: \d+ graphs refused .*?, (\d+) windows without one", line): runs[-1]["plain"] = int(m[1])
    seen = {"today's": collections.Counter(), "all": collections.Counter()}
    most = max((arm(env)[0] for _, env in want), key=len, default=frozenset())
    today, compared = set(), 0
    for i, (run, env) in enumerate(want):   # what each run's tokens are held to: its prompts' at temperature 0, and the same run's above
        if run.startswith("logits="): continue
        keys = set(re.split("[,>]", run)) if float(env.get("FNX_BDECODE_TEMP") or 0) == 0 else {(run, env["FNX_BDECODE_TEMP"])}
        if not arm(env)[0]: today |= keys
        elif keys <= today: compared += 1
        else: wrong.append(f"run {i + 1} of {len(want)}, {short(run)}: no run with today's settings before it")
    if not compared: wrong.append("nothing is compared with today's settings")
    first = {}   # each run's rows, window by window, the first time it ran
    print(f"  {'run':28s} {'windows':>7s} {'recorded':>8s}  rows a window: how many windows")
    for i, (run, env) in enumerate(want):
        on, more = arm(env)
        where = f"run {i + 1} of {len(want)}, {short(run)}, {told(on)}"
        if i >= len(runs) or runs[i]["run"] != (run if "=" not in run else run.split("=")[0] + "="):
            wrong.append(where + ": not in the log")
            break
        r = runs[i]
        if i >= len(had): wrong.append(where + ": its Engine did not say what it had on")
        elif had[i][0] != on or (had[i][1] == 3) != ("RING" in on): wrong.append(f"{where}: its Engine had {told(had[i][0])} on, ring {had[i][1]}")
        if "new" not in r: continue   # (a given text's scores)
        if r["groups"] != int(env.get("FNX_PIPE_GROUPS") or 1): wrong.append(f"{where}: {r['groups']} groups of streams")
        if not r["rows"]: wrong.append(where + ": does not say how many rows its windows had")
        if r["new"] is None: wrong.append(where + ": does not say how many graphs it recorded")
        elif r["new"] and not env.get("FNX_DS41_GRAPH_LIMIT"): wrong.append(f"{where}: {r['new']} windows did not find the graph recorded for them")
        # the same tokens in the same windows: a read that ends beside them, and experts that move, make them others
        if ">" not in run and not int(env.get("FNX_DS41_ADAPT") or 0):
            key = (run, *(env.get(k) or "" for k in ("FNX_PIPE_GROUPS", "FNX_BDECODE_TEMP", "FNX_DS41_BULK_ROWS")))
            if not on: first.setdefault(key, r["rows"])
            elif key not in first: first[key] = r["rows"]   # (three streams and the pair of a long and a short one run with the new settings first)
            if r["rows"] != first.get(key, r["rows"]): wrong.append(where + ": its windows had other rows than the run it is held to")
        rows = collections.Counter(r["rows"])
        if on in (frozenset(), most): seen["today's" if not on else "all"].update(rows)
        print(f"  {short(run):28s} {len(r['rows']):7d} {r['new'] if r['new'] is not None else '?':>8}  {' '.join(f'{t}:{c}' for t, c in sorted(rows.items()))}   {told(on)}{''.join('; ' + m for m in more)}")
    if late:   # nothing behind the window that failed may take a card's flag away: it is all that keeps the next one's tokens back
        if not fault: wrong.append("a card that is late: not a word of which cards flagged the window")
        else:
            if not fault[1]: wrong.append("a card that is late: no window was queued behind the one that failed")
            if not any(fault[0]) or (lost := [str(c) for c, (then, now) in enumerate(zip(fault[0], fault[2])) if then & ~now]):
                wrong.append(f"a card that is late: {'cards ' + ', '.join(lost) + ' lost their flag to a window behind it' if any(fault[0]) else 'no card flagged the window'}")
        if len(asked_after) < 7: wrong.append("a card that is late: not everything was asked for a result after it")
        wrong += ["a card that is late: after it " + way for way in asked_after if not way.endswith(" refuses")]
    if len(had) > len(want) + late or len(runs) > len(want): wrong.append(f"{len(runs)} runs and {len(had)} Engines in the log, {len(want)} asked for")
    for who, rows in seen.items():
        if gone := [str(t) for t in range(1, 17) if not rows[t]]: wrong.append(f"no window of {', '.join(gone)} rows with {who} settings")
    for w in wrong: print("NOT AS IT SHOULD BE:", w)
    print(f"{min(len(runs), len(want))} of {len(want)} runs, {compared} of them held to today's settings, {sum(len(r['rows']) for r in runs)} windows")
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main())
