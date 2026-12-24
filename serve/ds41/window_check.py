#!/usr/bin/env python3
"""window_check.py list N RUN...          the arms and runs that window.sh asks for, a line each
window_check.py OUT NAME N [old] [late=CARD,WINDOW] RUN...      did they happen as asked? With late= the last of them is the one whose card comes late. OUT/NAME.log and .err, FNX_BDECODE_TIMES=1 (N, the tokens a stream, is same_tokens.py's to check)

For every run: the settings its Engine really had (its own line in the .err), how many groups of streams took turns, how many rows each window had, and whether a window had to record its
graph (they are recorded before the first request, and every window has to find its own). For every text that is scored: windows of each size from 1 to 16 rows, in that very run.
Where a run asks for more, that it came: a prompt in windows of 32 rows, experts that moved and were compared with the file, windows beside a read. Of a text's scores: that all places
are there, in the file too. Of the run whose card is late (late=, as the shell asked for it): that the runner was given that card and window, that this window failed and no other, that its Engine had the settings it was asked for and, with ASK_NARROW, that this card asks the CPU, that every card's flag is there and stays, that nothing was given out of it, and that all refuses afterwards. Exit 1 when anything of that is missing, or
a run with new settings has none with today's before it to be held to, or took a tenth more windows than that one. (Not the same rows in every window: the planner counts what the last draft pass took, batch.cpp,
so between several streams a row more or less can hang on a clock; which runs that befell is told. same_tokens.py compares the tokens, window.sh the scores.)"""
import collections
import re
import struct
import sys

SETTINGS = "RING ROUTER16 SMALL_CODE MERGE ENGRAM_SHARE SHARE SCORE_SHARE SUM_HALVES WITNESS_APART SHARED_PLANES LOADS_FIRST WEIGHTS_ONCE SHARE_ONE LEAN_ATTENTION ASK_NARROW ONE_FENCE SUM_QUADS".split()
EIGHT = SETTINGS[:8]   # (WIN_ALL; the others are WIN_MORE)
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


def told(on):
    def part(names, whole):
        some, none = [s for s in names if s in on], [s for s in names if s not in on]
        return whole if not none else f"{whole} but {', '.join(none)}" if len(some) > len(names) / 2 else ", ".join(some)
    return " and ".join(x for x in (part(EIGHT, "all"), part(SETTINGS[8:14], "more"), ", ".join(s for s in SETTINGS[14:] if s in on)) if x) or "today's"


def read(out, name):
    """what the lab says it did: [runs], [Engines], the late card's run"""
    runs, engines, late, beside = [], [], {}, None
    for line in open(f"{out}/{name}.err", errors="replace"):
        if m := re.match(r"ds41 window settings: (.*); ring (\d)(?:; cards ([\d ]+) ask the CPU)?", line):
            engines.append(dict(on=frozenset(x.replace("FNX_DS41_", "") for x in m[1].split(", ") if x != "none"), ring=int(m[2]), asks=[int(c) for c in (m[3] or "").split()], parts=None, wide=0))
        elif (m := re.match(r"ds41 pool: answers in (\d) part", line)) and engines: engines[-1]["parts"] = int(m[1])
        elif (m := re.match(r"ds41 prompt pipeline: full_windows=(\d+) width=(\d+) ", line)) and engines: engines[-1]["wide"] += int(m[1]) * (m[2] == "32")
        elif m := re.match(r"ds41 fault: window (\d+): the cards' error words([ \d]+); when the (\d+) behind it are through([ \d]+)", line):
            late.update(window=int(m[1]), then=[int(x) for x in m[2].split()], behind=int(m[3]), after=[int(x) for x in m[4].split()])
        elif m := re.match(r"ds41 fault: asked after it: (.*)", line): late["asked"] = m[1].split("; ")
        elif m := re.match(r"lanes_decode: ticket (\d+) failed with (\d+) of its tokens given out", line): late["counted"], late["given"] = int(m[1]), int(m[2])
    for line in open(f"{out}/{name}.log", errors="replace"):
        if m := re.match(r"lanes_decode set FNX_DS41_LATE_CARD=(.*)", line): late["told"] = m[1].strip()
        elif m := re.match(r"lanes_decode logits \S+: (\d+) places, windows(.*)", line):
            runs.append(dict(run="logits=", places=int(m[1]), rows=[int(t) for x in m[2].split() for t in [x.split(":")[0]] * int(x.split(":")[1])]))
        elif m := re.match(r"lanes_decode (\S+): lane \d+'s \d+ tokens read in .*; beside it (\d+) windows", line): beside = int(m[2])   # (it comes before its run's own line)
        elif m := re.match(r"lanes_decode (\S+) \(\d+ lanes(?:, (\d+) groups interleaved)?\): prompts read", line):
            runs.append(dict(run=m[1], groups=int(m[2] or 1), rows=[], new=None, moved=None, beside=beside))
            beside = None
        elif not runs or "new" not in runs[-1]: continue
        elif m := re.match(r"lanes_decode times \S+?:( .*)", line): runs[-1]["rows"] = [int(x.split(":")[0]) for x in m[1].split()]
        elif m := re.match(r"lanes_decode \S+ \(\d+ lanes, \d+ groups?\): (\d+) graphs captured", line): runs[-1]["new"] = int(m[1])
        elif m := re.match(r"ds41 adapt: (\d+) card slices in VRAM and \d+ in RAM of (\d+) of the (\d+) experts moved, all as in the file", line): runs[-1]["moved"] = int(m[1]), int(m[2]), int(m[3])
    return runs, engines, late


def places(path):
    """how many places' scores a file holds (fnx_run.cpp's run_logits, 64 a place); None: it is no such file, or holds another number of them than it says"""
    try: data = open(path, "rb").read()
    except OSError: return None
    if len(data) < 16 or data[:4] != b"LGR1": return None
    k, prompt = struct.unpack_from("<Ii", data, 4)
    at = 12 + 4 * prompt
    if prompt < 0 or len(data) < at + 4: return None
    says = struct.unpack_from("<i", data, at)[0]
    return says if k == 64 and len(data) - at - 4 == says * (8 + 8 * k) else None


def fault(late, asked, cards):
    """what is wrong with the run whose card came late; asked: CARD,WINDOW, as the shell wanted it"""
    if not asked: return ["nobody asked for one"]
    wrong, window = [], int(asked.split(",")[1])
    if late.get("told") != asked: wrong.append(f"the runner was given {late.get('told', 'none')}, not {asked}")
    if "then" not in late: return wrong + ["not a word of which cards flagged the window"]
    if late["window"] != window: wrong.append(f"window {late['window']} failed, not {window}")
    if late.get("counted") != window: wrong.append(f"the tokens given out were counted for window {late.get('counted', 'none')}, not {window}")
    if len(late["then"]) != cards or len(late["after"]) != cards: wrong.append(f"{len(late['then'])} cards' error words and {len(late['after'])} after it, of {cards} cards")
    if not any(late["then"]): wrong.append("no card flagged the window")
    if lost := [str(c) for c in range(min(len(late["then"]), len(late["after"]))) if late["then"][c] & ~late["after"][c]]: wrong.append(f"cards {', '.join(lost)} lost their flag to a window behind it")
    if not late["behind"]: wrong.append("no window was queued behind the one that failed")
    if late.get("given") != 0: wrong.append(f"{late.get('given', 'nobody knows how many')} tokens of the window that failed were given out")
    if len(late.get("asked", [])) < 8: wrong.append("not everything was asked for a result after it")
    return wrong + ["after it " + way for way in late.get("asked", []) if not way.endswith(" refuses")]


def main():
    if sys.argv[1] == "list":
        for i, (run, env) in enumerate(asked(sys.argv[3:]), 1): print(f"{i:3d}  {short(run):28s} {told(arm(env)[0])}{''.join('; ' + m for m in arm(env)[1])}")
        return 0
    out, name, args = sys.argv[1], sys.argv[2], sys.argv[4:]
    old = args[:1] == ["old"]   # a build whose log does not say in how many parts the CPU answers. Then nobody knows it, and the summary says so; without this word a log that is silent is a fault
    args = args[old:]
    who = args.pop(0)[5:] if args and args[0].startswith("late=") else ""
    want, (runs, had, late) = asked(args), read(out, name)
    last = want.pop() if who else None   # (it gives nothing, so it isn't one of the runs in the log)
    # In how many parts the CPU answers: one where the pool adds its two up, then two everywhere else; in a lab without that setting the same everywhere
    summed = lambda env: env.get("FNX_DS41_ANSWER_SUM") == "1"
    plain = 2 if any(summed(env) for _, env in [*want, *([last] if last else [])]) else had[0]["parts"] if had else None
    def answers(engine, env):
        want = 1 if summed(env) else plain
        if engine["parts"] is None: return "" if old else "its Engine did not say in how many parts the CPU answers"
        return "" if engine["parts"] == want else f"the CPU's answers came in {engine['parts']} parts, not {want}"
    wrong, first = [], {}   # first: each run's rows, window by window, the first time it ran
    today, compared = set(), 0
    for i, (run, env) in enumerate(want):   # what each run's tokens are held to: its prompts' at temperature 0, and the same run's above
        if run.startswith("logits="): continue
        keys = set(re.split("[,>]", run)) if float(env.get("FNX_BDECODE_TEMP") or 0) == 0 else {(run, env["FNX_BDECODE_TEMP"])}
        if not arm(env)[0]: today |= keys
        elif keys <= today: compared += 1
        else: wrong.append(f"run {i + 1} of {len(want)}, {short(run)}: no run with today's settings before it")
    if not compared: wrong.append("nothing is compared with today's settings")
    print(f"  {'run':28s} {'windows':>7s} {'recorded':>8s}  rows a window: how many windows")
    for i, (run, env) in enumerate(want):
        on, more = arm(env)
        where = f"run {i + 1} of {len(want)}, {short(run)}, {told(on)}"
        if i >= len(runs) or runs[i]["run"] != (run if "=" not in run else run.split("=")[0] + "="):
            wrong.append(where + ": not in the log")
            break
        r = runs[i]
        if i >= len(had): wrong.append(where + ": its Engine did not say what it had on")
        elif had[i]["on"] != on or (had[i]["ring"] == 3) != ("RING" in on): wrong.append(f"{where}: its Engine had {told(had[i]['on'])} on, ring {had[i]['ring']}")
        elif said := answers(had[i], env): wrong.append(f"{where}: {said}")
        rows = collections.Counter(r["rows"])
        if "new" not in r:   # (a given text's scores)
            if gone := [str(t) for t in range(1, 17) if not rows[t]]: wrong.append(f"{where}: no window of {', '.join(gone)} rows")
            _, text, _, file = run.split("=", 1)[1].split(",")
            whole, held = int(text.split(":")[1]) if text.startswith("last:") else None, places(file)
            if whole and (r["places"], held) != (whole, whole): wrong.append(f"{where}: {r['places']} places scored and {'no whole file' if held is None else held} in {file.split('/')[-1]}, of {whole}")
            print(f"  {'scores':28s} {len(r['rows']):7d} {'':8s}  {' '.join(f'{t}:{c}' for t, c in sorted(rows.items()))}   {told(on)}")
            continue
        if r["groups"] != int(env.get("FNX_PIPE_GROUPS") or 1): wrong.append(f"{where}: {r['groups']} groups of streams")
        if not r["rows"]: wrong.append(where + ": does not say how many rows its windows had")
        if r["new"] is None: wrong.append(where + ": does not say how many graphs it recorded")
        elif r["new"] and not env.get("FNX_DS41_GRAPH_LIMIT"): wrong.append(f"{where}: {r['new']} windows did not find the graph recorded for them")
        if env.get("FNX_DS41_BULK_ROWS") == "0" and i < len(had) and not had[i]["wide"]: wrong.append(where + ": its prompt was not read in windows of 32 rows")
        if int(env.get("FNX_DS41_BULK_BESIDE") or 0) and not r["beside"]: wrong.append(where + ": no window ran beside the read")
        if int(env.get("FNX_DS41_ADAPT_CHECK") or 0) and int(env.get("FNX_DS41_ADAPT") or 0) and not (r["moved"] and all(r["moved"])): wrong.append(where + ": no expert moved, or none on a card was compared")
        # the same tokens in the same windows: a read that ends beside them, and experts that move, make them others
        if ">" not in run and not int(env.get("FNX_DS41_ADAPT") or 0):
            sampled = tuple(m for m in more if m.split("=")[0] not in ("BDECODE_TEMP", "PIPE_GROUPS", "BULK_ROWS")) if float(env.get("FNX_BDECODE_TEMP") or 0) else ()   # (such a stream draws by its windows: another draft pass, another plan, other tokens)
            key = (run, sampled, *(float(env.get(k) or usual) for k, usual in (("FNX_PIPE_GROUPS", 1), ("FNX_BDECODE_TEMP", 0), ("FNX_DS41_BULK_ROWS", 4096), ("FNX_DS41_ANSWER_SUM", 0), ("FNX_DS41_ANSWER_QUADS", 0), ("FNX_DS41_SUM_QUADS", 0))))   # (set back is as never set; a sum in another order, or a rounded one, writes texts of its own)
            if not on: first.setdefault(key, r["rows"])
            elif key not in first: first[key] = r["rows"]   # (three streams and the pair of a long and a short one run with the new settings first)
            held = first.get(key, r["rows"])
            if len(r["rows"]) > 1.1 * len(held): wrong.append(f"{where}: {len(r['rows'])} windows, and {len(held)} in the run it is held to")
            elif r["rows"] != held: more = [*more, f"other rows in its windows than the run it is held to ({len(held)} there)"]
        print(f"  {short(run):28s} {len(r['rows']):7d} {r['new'] if r['new'] is not None else '?':>8}  {' '.join(f'{t}:{c}' for t, c in sorted(rows.items()))}   {told(on)}{''.join('; ' + m for m in more)}")
    if last:
        on, mine = arm(last[1])[0], had[len(want)] if len(had) > len(want) else None
        if not mine: wrong.append("a card that is late: its Engine did not say what it had on")
        elif mine["on"] != on: wrong.append(f"a card that is late: its Engine had {told(mine['on'])} on, not {told(on)}")
        elif said := answers(mine, last[1]): wrong.append(f"a card that is late: {said}")
        elif "ASK_NARROW" in on and int(who.split(",")[0]) not in mine["asks"]: wrong.append(f"a card that is late: card {who.split(',')[0]} asks the CPU for nothing, {' and '.join(map(str, mine['asks'])) or 'nobody knows which'} do")
    if late or who: wrong += ["a card that is late: " + x for x in fault(late, who, len(open(f"{out}/cards.txt").read().split(",")))]
    if len(had) > len(want) + bool(who) or len(runs) > len(want): wrong.append(f"{len(runs)} runs and {len(had)} Engines in the log, {len(want)} asked for")
    if silent := sum(e["parts"] is None for e in had): print(f"NOT PROVEN: in how many parts the CPU answered in {silent} of {len(had)} Engines, which do not say it (OLD=1: an older build)")
    for w in wrong: print("NOT AS IT SHOULD BE:", w)
    print(f"{min(len(runs), len(want))} of {len(want)} runs, {compared} of them held to today's settings, {sum(len(r['rows']) for r in runs)} windows")
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main())
