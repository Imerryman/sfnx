#!/usr/bin/env python3
"""same_tokens.py LOG [N RUN...]: does each stream of a lab log write what its prompt was answered with first? FNX_BDECODE_IDS=1.

A shorter answer is another one. At temperature 0 a prompt has one answer, whoever it shares its windows with, for each way to read it that adds a row's experts
up in other pieces, or adds them in another order or rounded (PIECES: other last bits, and tokens later): each is held to the first run of its own kind. A sampled stream draws by its windows, from the lane's own seed: it is held to the first run of the same lanes under the same settings but those that no token may depend on (FREE). Experts that move have a
stream's tokens depend on what ran before: those are compared, and may differ. What the script exported counts as set, so this is to run where the lab ran.

FNX_BDECODE_BITS=1: what a read leaves of a prompt is the same to the last bit in every arm with experts that stay, whether somebody writes beside it or not. Only
FNX_DS41_BULK_BESIDE and _BULK_ROWS may change it, which add a row's experts up in other pieces.

N RUN...: the lab's own arguments. Then each of those runs has to be in the log, in their order, with N tokens from every lane; each comparison has to be
there and to have held; and what a setting is there to provoke has to have happened: the ring's tags begun again (FNX_DS41_RING_TAGS), a graph refused on a
card behind the first and others dropped for it or its window run without (FNX_DS41_GRAPH_LIMIT), nothing taken of full cards (FNX_BDECODE_LEAVE_MIB).

Exit 1 when one differs in an arm where none may, or something is not there."""
import os
import re
import sys

log, asked = sys.argv[1], sys.argv[2:]
FREE = {"FNX_DS41_RING_TAGS", "FNX_DS41_GRAPH_LIMIT", "FNX_BDECODE_LEAVE_MIB"}
EXACT = {"FNX_DS41_" + k for k in "WINDOW_FAST RING ROUTER16 SMALL_CODE MERGE SHARE SUM_HALVES SCORE_SHARE ENGRAM_SHARE "
         "WITNESS_APART SHARED_PLANES LOADS_FIRST WEIGHTS_ONCE SHARE_ONE LEAN_ATTENTION ASK_NARROW ONE_FENCE".split()}   # no bit may hang on these either
COMPARED = {"1": "rows shed against none", "2": "whole chunks against", "3": "stopped, parked and read on", "0": "against windows", "": "against windows"}
PIECES = ("FNX_DS41_BULK_BESIDE", "FNX_DS41_BULK_ROWS", "FNX_DS41_BULK_LEAST", "FNX_DS41_BULK_COPY", "FNX_DS41_BULK_CPU_US", "FNX_DS41_ANSWER_SUM", "FNX_DS41_ANSWER_QUADS", "FNX_DS41_SUM_QUADS")
missing, runs, changed, full, bits = [], [], {}, None, {}   # runs: what the log has, in order; changed: what the log itself has set by then
env = {k: v for k, v in os.environ.items() if k.startswith("FNX_") and v}
for line in open(log, errors="replace"):
    line = line.rstrip("\n")
    if "FAILED" in line: missing.append("a comparison failed: " + line[:200])
    if m := re.match(r"lanes_decode set (\w+)=(.*)", line):
        env = {**{k: v for k, v in env.items() if k != m[1]}, **({m[1]: m[2]} if m[2] else {})}
        changed = {**changed, m[1]: m[2]}
    elif re.match(r"ds41 bulk.*? rows:", line): runs.append(dict(name="bulk=", said=line))
    elif line.startswith("lanes_decode ds41 parked and brought back"): runs.append(dict(name="parked=", said=line))
    elif line.startswith("lanes_decode logits "): runs.append(dict(name="logits=", said=line))
    elif m := re.match(r"lanes_decode: the cards are full, ([\d /]+) MiB free", line): full = [int(x) for x in m[1].split("/")]   # (for the run that comes)
    elif m := re.match(r"lanes_decode bits lane=(\d+): (\w+)", line): bits[int(m[1])] = m[2]
    elif m := re.match(r"lanes_decode (\S+) \((\d+) lanes", line):
        if not runs or runs[-1]["name"] != m[1] or runs[-1]["ids"]: runs.append(dict(name=m[1], env=env, changed=changed, ids={}, did=None, took=None, full=full, bits=bits)); full, bits = None, {}
    elif runs and "ids" in runs[-1]:
        if m := re.match(r"lanes_decode ids lane=(\d+):(.*)", line): runs[-1]["ids"][int(m[1])] = m[2].split()
        elif m := re.match(r"lanes_decode \S+: (\d+) graphs refused .*?, (\d+) dropped .*?, (\d+) windows without one, ring tags begun again (\d+) times", line):
            runs[-1]["did"] = dict(zip(("refused", "dropped", "plain", "tags"), map(int, m.groups())))
        elif m := re.match(r"lanes_decode \S+: (\d+) buffers and graphs made on the full cards", line): runs[-1]["took"] = int(m[1])

# Settings that no bit may hang on, and a prompt read as in the first run: then somebody without them has to have answered it before, greedily. (Not so for a kind of its own, PIECES: its first run has nobody)
newer = lambda env: env.get("FNX_DS41_RING") == "3" or any(env.get(k) == "1" for k in EXACT - {"FNX_DS41_WINDOW_FAST", "FNX_DS41_RING"})
kind = lambda env: tuple(env.get(k, "") for k in PIECES)
first, left, same, other, equal, compared = {}, {}, 0, 0, 0, 0   # first, left: [key]: which run it was, and what that had; compared: with another run
for at_run, r in enumerate(runs):
    if "ids" not in r: continue
    names, moving = re.split("[,>]", r["name"]), r["env"].get("FNX_DS41_ADAPT", "0") != "0"
    empty = ", ".join(f"lane {lane}" for lane, ids in sorted(r["ids"].items()) if not ids) or ("" if r["ids"] else "any lane")
    if empty: missing.append(f"{r['name']}: no token of {empty} to compare (FNX_BDECODE_IDS=1)")
    greedy = float(r["env"].get("FNX_BDECODE_TEMP", "0.6")) == 0   # (0.6: the lab's own)
    rest = sorted((k, v) for k, v in r["env"].items() if k not in FREE | EXACT)
    for lane, ids in sorted(r["ids"].items()):
        key = (names[lane], moving, *(r["env"].get(k, "") for k in PIECES)) if greedy else (r["name"], lane, *rest)
        if key not in first and any(r["env"].get(k) for k in FREE): missing.append(f"{r['name']} lane {lane}: no run before it without " + ", ".join(sorted(FREE & r["env"].keys())))
        was, want = first.setdefault(key, (at_run, ids))
        compared += was != at_run
        if was == at_run and greedy and not moving and newer(r["env"]) and kind(r["env"]) == kind(next(x["env"] for x in runs if "ids" in x)):
            missing.append(f"{r['name']} lane {lane}: nobody has answered this prompt before without the settings that may not change a token, at temperature 0")
        at = next((i for i, (a, b) in enumerate(zip(want, ids)) if a != b), None if len(want) == len(ids) else min(len(want), len(ids)))
        same, other = same + (at is None), other + (at is not None)
        if at is not None:
            print(f"  {r['name']} lane {lane}: other tokens from {at} of {len(want)}; " + " ".join(k.replace("FNX_", "") + "=" + v for k, v in r["changed"].items() if v))
            if not moving: missing.append(f"{r['name']} lane {lane} writes something else")
    for lane, said in sorted(r["bits"].items()):
        if moving: continue
        key = (names[lane], *(r["env"].get(k, "") for k in PIECES))
        was, bit = left.setdefault(key, (at_run, said))
        compared += was != at_run
        ok = bit == said
        equal += ok
        if not ok: missing.append(f"{r['name']} lane {lane}: its read left other bits; " + " ".join(k.replace("FNX_", "") + "=" + v for k, v in r["changed"].items() if v))

if asked:
    n, env, want = int(asked[0]), {}, []
    for a in asked[1:]:
        if a[0] == "@": env[a[1:].split("=", 1)[0]] = a.split("=", 1)[1]
        else: want.append((a, dict(env)))
    for i, (a, env) in enumerate(want):
        r = runs[i] if i < len(runs) else None
        where = f"run {i + 1} of {len(want)}, {a[:80]}" + "".join(f" {k}={v}" for k, v in env.items() if v)
        if r is None or r["name"] != (a if "=" not in a else a.split("=")[0] + "="):
            missing.append(f"{where}: not in the log" + (f", which has {r['name']}" if r else ""))
            break   # (what comes behind it is in another place)
        if a.startswith("bulk=") and COMPARED[env.get("FNX_DS41_BULK_AGAINST", "")] not in r["said"]: missing.append(f"{where}: compared {r['said'][:80]}")
        if a.startswith("parked=") and not r["said"].endswith("the same bits"): missing.append(f"{where}: {r['said'][:200]}")
        if "ids" not in r: continue
        lanes, did = len(re.split("[,>]", a)), r["did"] or {}
        if sorted(r["ids"]) != list(range(lanes)): missing.append(f"{where}: tokens of lanes {sorted(r['ids'])}, not of {lanes}")
        missing += [f"{where}: lane {lane} wrote {len(ids)} tokens, not {n}" for lane, ids in r["ids"].items() if len(ids) != n]
        if env.get("FNX_BDECODE_BITS") == "1" and sorted(r["bits"]) != list(range(lanes)): missing.append(f"{where}: does not say what bits its lanes' reads left")
        if env.get("FNX_DS41_RING_TAGS") and not did.get("tags"): missing.append(f"{where}: the ring's tags never began again")
        if limit := env.get("FNX_DS41_GRAPH_LIMIT"):
            if not did.get("refused"): missing.append(f"{where}: no graph was refused on a card behind the first")
            if not did.get("dropped" if int(limit) else "plain"): missing.append(f"{where}: " + ("no graph was dropped for another" if int(limit) else "no window ran without a graph"))
        if leave := int(env.get("FNX_BDECODE_LEAVE_MIB") or 0):
            if not r["full"] or not all(leave <= mib <= leave + 3 for mib in r["full"]): missing.append(f"{where}: the cards were not full: {r['full']} MiB free")
            if r["took"] != 0: missing.append(f"{where}: took {r['took']} pieces of the full cards" if r["took"] else f"{where}: does not say what it took of the full cards")
    if len(runs) > len(want): missing.append(f"{len(runs)} runs in the log, {len(want)} asked for")
    if not want: missing.append("no run was asked for")
elif not compared: missing.append("nothing to compare: no prompt has been answered twice under settings that allow it (FNX_BDECODE_IDS=1, FNX_BDECODE_BITS=1)")
for m in missing: print("NOT AS IT SHOULD BE:", m)
print(f"{same} streams write what their prompt was answered with first, {other} do not" + (f"; {equal} reads left the bits of the first with their prompt" if left else ""))
sys.exit(bool(missing))
