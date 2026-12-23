#!/usr/bin/env python3
"""What drawn drafts would be worth, from a log of FNX_DRAFT_ODDS (src/draft_odds.hpp): numbers in, tables out.

    draft_odds.py LOG [LOG...]      LOG best taken with FNX_BLOCK_CONF=0 FNX_BATCH_FIXED=5: every place of every window, also those that are not offered today

The question it answers: DSpark states the chance that a draft drawn from its distribution stands; the engine offers its best token. SHARE is how much of the gap between what is said and what
the best token keeps a drawn draft wins back: 1, the stated chances are right for drawn drafts; 0, drawing brings nothing. A place counts with the chance that it is reached.
The rules at the end are worked out on every window by the chances logged for it; what a rule has to learn first (how often a best token stands that is said to stand x) it learns on the other half.
Behind the first place the log knows only the chain of best tokens, so what is said there of drawn drafts takes them to do as well behind a drawn token.

"The surer of the two" needs no fitting: a drafter whose probabilities are right on average has its best token stand as often as it gives it probability (q1), and a drawn one as often as it
says; both are known before the draw. So a place takes the best token where q1 is above what is said, and a drawn one elsewhere."""
import math
import random
import sys

HEAD = ("lane", "tokens", "temperature", "top_p", "offered", "kept")
COLUMNS = ("said", "best", "drawn", "q1", "p1", "w0.5", "w0.7", "w0.85", "w1.25", "w1.6", "two", "four", "second")
COST = {"six cards, two streams": (19.18, 4.57), "six, one": (25.05, 4.78), "eight, two": (12.84, 1.87), "eight, one": (22.50, 3.20)}   # ms a window = a + b rows: the first two measured 2026-12-23, the others modelled
LEAST = 0.35   # FNX_BLOCK_REACH


def windows(paths, heads=None):
    """[[place, ...], ...]: a place is a dict of COLUMNS. heads: takes what each line begins with"""
    out = []
    for path in paths:
        for n, line in enumerate(open(path), 1):
            if line.startswith("#") or not line.endswith("\n"): continue   # (the last line may have been cut off with the engine)
            head, *places = line.split("|")
            f = head.split()
            rows = [[float(x) for x in p.split()] for p in places]
            if len(f) != 7 or f[0] not in "wd" or int(f[5]) != len(rows) or any(len(r) != len(COLUMNS) for r in rows): sys.exit(f"{path}:{n}: not a line of FNX_DRAFT_ODDS")
            out.append([dict(zip(COLUMNS, r)) for r in rows])
            if heads is not None: heads.append({**dict(zip(HEAD, map(float, f[1:]))), "by": "drawn" if f[0] == "d" else "best"})
    return out


def reached(w, of="best"):
    """(place number, place, chance that a window gets there) of one window"""
    p = 1.0
    for j, x in enumerate(w):
        yield j, x, p
        p *= x[of]


def stood(W, heads):
    """places reached in fact, drafts that stood, how many the log's own chances expect, and the standard errors between them: `best` is the chance of each where best tokens were offered, else `drawn`"""
    n = s = e = v = 0.0
    for w, h in zip(W, heads):
        for j, x in enumerate(w[:int(h["kept"]) + 1]): n += 1; s += j < h["kept"]; e += x[h["by"]]; v += x[h["by"]] * (1 - x[h["by"]])
    return n, s, e, (s - e) / math.sqrt(v) if v else 0.0


def share(said, best, drawn): return (drawn - best) / (said - best) if said - best > 1e-9 else float("nan")


def offers(w, least=LEAST):
    """the places number 1 would offer in a window: (chance to get there, place)"""
    seen, out = 1.0, []
    for _, x, p in reached(w):
        seen *= x["said"]
        if seen < least: break
        out.append((p, x))
    return out


def stretches(W, heads, size=200):
    """each window's stretch: up to `size` windows of one reply. What is said of the text is as sure as these are many, not the windows"""
    of, on, n = [], {}, 0
    for k in range(len(W)):
        h = heads[k] if heads else {"lane": 0, "tokens": k}
        last = on.get(h["lane"])
        if last is None or h["tokens"] < last[0] or last[2] == size: last = [0, n, 0]; n += 1
        of.append(last[1]); on[h["lane"]] = [h["tokens"], last[1], last[2] + 1]
    return of


def summed(of, rows):
    """rows of numbers, one a window, summed by stretch"""
    out = [[0.0] * len(rows[0]) for _ in range(max(of) + 1)]
    for s, row in zip(of, rows):
        for i, v in enumerate(row): out[s][i] += v
    return out


def spread(parts, value, times=600):
    """95% of what `value` says of the sums over other stretches of the same kind: as many as there are, drawn anew, the same ones at every call"""
    if len(parts) < 10: return None
    r = random.Random(1); got = sorted(v for v in (value([sum(c) for c in zip(*r.choices(parts, k=len(parts)))]) for _ in range(times)) if v == v)
    return (got[len(got) * 25 // 1000], got[len(got) * 975 // 1000]) if got else None


def interval(W, heads, size=200, times=600):
    """the share's, and how many stretches it is from"""
    parts = summed(stretches(W, heads, size), [total(offers(w)) for w in W])
    sure = spread(parts, lambda s: share(s[1] / s[0], s[2] / s[0], s[3] / s[0]) if s[0] else float("nan"), times)
    return sure and (*sure, len(parts))


def total(rows):
    """sums of weight, said, best, drawn over (weight, place)"""
    s = [0.0] * 4
    for p, x in rows:
        for i, v in enumerate((1.0, x["said"], x["best"], x["drawn"])): s[i] += p * v
    return s


def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def line(name, rows):
    n, said, best, drawn = total(rows)
    if n < 1: return [name, "0", "-", "-", "-", "-"]
    return [name, f"{n:.0f}", f"{100 * said / n:.1f}%", f"{100 * best / n:.1f}%", f"{100 * drawn / n:.1f}%", f"{share(said / n, best / n, drawn / n):.2f}"]


def curve(W):
    """how often the best token stands (0) and a drawn one (1), by place and what is said: straight lines between the means of twelve equal parts"""
    out = {}
    for j in range(5):
        rows = sorted(((x["said"], x["best"], x["drawn"], p) for w in W for k, x, p in reached(w) if k == j), key=lambda r: r[0])
        parts = [rows[len(rows) * i // 12:len(rows) * (i + 1) // 12] for i in range(12)]
        pts = [[sum(r[3] * r[c] for r in q) / max(1e-9, sum(r[3] for r in q)) for c in (0, 1, 2)] for q in parts if q]
        out[j] = pts or [[0.5, 0.5, 0.5]]
    return out


def at(curve_, j, said, which):
    pts = curve_[min(j, 4)]
    if said <= pts[0][0]: return pts[0][which] * said / max(pts[0][0], 1e-9)
    for (a, *u), (b, *v) in zip(pts, pts[1:]):
        if said <= b: return u[which - 1] + (v[which - 1] - u[which - 1]) * (said - a) / max(b - a, 1e-9)
    return pts[-1][which]


def play(W, know, rule, least=LEAST):
    """each window's expected tokens and rows by a rule. A place is offered by what is known before its draw: what is said, its number, the curves `know`"""
    out = []
    for w in W:
        p = kept = 1.0; n = 0; seen = 1.0   # kept: the chance that all before stand, by the rule's own reckoning; p: as it is
        if rule == "last":   # the best tokens, only the last of them drawn: the length by the best rate
            f = [at(know, j, x["said"], 1) for j, x in enumerate(w)]; s = [max(f[j], at(know, j, x["said"], 2)) for j, x in enumerate(w)]; best = (0.0, 0); r = 1.0; sofar = 0.0
            for j in range(len(w)): best = max(best, (sofar + r * s[j] - least * (j + 1), j + 1)); sofar += r * f[j]; r *= f[j]
            n = best[1]; t = 1.0; r = 1.0
            for j in range(n): r *= w[j]["best" if j < n - 1 else "drawn"]; t += r
            out.append((t, 1 + n)); continue
        if rule == "today":   # src/batch_plan.hpp: chances of 0.7 and more, of these as many as its own prices say
            r = t = 1.0; best = (1 / 33.6, 0)
            for j, x in enumerate(w):
                if x["said"] < 0.7: break
                r *= x["said"]; t += r; best = max(best, (t / (33.6 + 4.6 * (j + 1)), j + 1))
            w = w[:best[1]]
        t = 1.0
        for j, x in enumerate(w):
            if rule == "today": stands = x["best"]
            elif rule == "best":
                kept *= at(know, j, x["said"], 1)
                if kept < least: break
                stands = x["best"]
            elif rule == "drawn":
                seen *= x["said"]
                if seen < least: break
                stands = x["drawn"]
            elif rule == "surer":
                seen *= max(x["said"], x["q1"])
                if seen < least: break
                stands = x["best"] if x["q1"] > x["said"] else x["drawn"]
            else:   # either: whichever is known to stand more often there
                f, s = at(know, j, x["said"], 1), at(know, j, x["said"], 2); kept *= max(f, s)
                if kept < least: break
                stands = x["drawn"] if s > f else x["best"]
            p *= stands; t += p; n += 1
        out.append((t, 1 + n))
    return out


def mean(played): return tuple(sum(c) / len(played) for c in zip(*played))


def report(W, heads=()):
    P = [(j, p, x) for w in W for j, x, p in reached(w)]
    full = sum(len(w) == 5 for w in W)
    print(f"{len(W)} windows, {full} with all five places; {sum(p for _, p, _ in P):.0f} places reached\n")
    if not P: return None
    if heads:
        n, s, e, z = stood(W, heads)
        print(f"Does the log fit what happened? Of {n:.0f} places reached {100 * s / n:.2f}% stood; its own chances expect {100 * e / n:.2f}% ({z:+.1f} standard errors)." + ("" if abs(z) < 4 else " **IT DOES NOT: nothing below can be trusted.**") + "\n")
    print("**By place**\n"); print(table(["place", "reached", "said", "best token stands", "drawn one would", "share"], [line(str(j + 1), [(p, x) for k, p, x in P if k == j]) for j in range(5)]))
    print("**By what is said**\n"); print(table(["said", "reached", "said", "best", "drawn", "share"], [line(f"{b / 10:.1f} to {b / 10 + .1:.1f}", [(p, x) for _, p, x in P if min(9, int(10 * x["said"])) == b]) for b in range(10)]))
    by = lambda lo, hi: [(p, x) for _, p, x in P if lo <= x["q1"] - x["said"] < hi]
    q1 = lambda rows: f"{100 * sum(p * x['q1'] for p, x in rows) / max(1e-9, sum(p for p, _ in rows)):.1f}%"
    edges = ((-2, -.2), (-.2, -.1), (-.1, 0), (0, .1), (.1, .2), (.2, 2))
    print("**By how much more probability the drafter gives its best token than it says a draw has** (q1 - said)\n")
    print(table(["q1 - said", "reached", "said", "best", "drawn", "share", "q1"], [line(f"{max(lo, -1):+.1f} to {min(hi, 1):+.1f}", by(lo, hi)) + [q1(by(lo, hi))] for lo, hi in edges]))
    zone = lambda lo, hi: [(p, x) for _, p, x in P if lo <= x["said"] < hi]
    offered = [o for w in W for o in offers(w)]
    print("**Where it counts**\n"); print(table(["places", "reached", "said", "best", "drawn", "share"], [line("offered today (0.7 and more)", zone(.7, 2)), line("0.35 to 0.7", zone(.35, .7)), line("under 0.35", zone(0, .35)), line(f"offered by the product of {LEAST}", offered)]))
    n = total([(p, x) for _, p, x in P])[0]
    print("**A sharper or flatter draw, or one among a few** (what stands at the places reached)\n")
    print(table(["the drafter's temperature x 0.5", "0.7", "0.85", "1", "1.25", "1.6", "its two best", "four", "the model's own best token", "the drafter's second choice, as a row of its own"],
                [[f"{100 * sum(p * x[c] for _, p, x in P) / n:.1f}%" for c in ("w0.5", "w0.7", "w0.85", "drawn", "w1.25", "w1.6", "two", "four", "p1", "second")]]))
    a, b = W[::2], W[1::2]; ka, kb = curve(a), curve(b); base, played, of = {}, {}, stretches(W, heads)
    def one(half, know, rule, g):   # (the same for every price)
        key = (half is a, know is ka, rule, g)
        if key not in played: played[key] = play(half, know, rule, g)
        return played[key]
    names = (("today", "today: best token, 0.7 and more"), ("best", "best token, corrected chances, by price (no. 4)"), ("last", "only the last draft drawn (no. 2)"), ("drawn", "all drawn, product of what is said (no. 1)"), ("surer", "the surer of the two at every place"), ("either", "best or drawn, whichever stands more often there"))
    rows = []
    for rule, name in names:
        cells = []
        for cost, (u, v) in COST.items():
            grid = (LEAST,) if rule in ("today", "drawn", "surer") else (.2, .25, .3, .35, .4)
            rate = lambda played: (lambda t, r: t / (u + v * r))(*mean(played))
            ga = max(grid, key=lambda g: rate(one(b, kb, rule, g))); gb = max(grid, key=lambda g: rate(one(a, ka, rule, g)))   # (the price limit too from the other half)
            it = [None] * len(W); it[::2], it[1::2] = one(a, kb, rule, ga), one(b, ka, rule, gb); now = base.setdefault(cost, it)
            gain = lambda s: 100 * (s[0] / (u * s[4] + v * s[1]) * (u * s[4] + v * s[3]) / s[2] - 1); parts = summed(of, [(*x, *y, 1.0) for x, y in zip(it, now)])
            sure = spread(parts, gain); cells.append(f"{gain([sum(c) for c in zip(*parts)]):+.1f}%" + (f" ({sure[0]:+.1f} to {sure[1]:+.1f})" if sure and it is not now else ""))
        t, r = mean(it); rows.append([name, f"{t:.2f}, {r - 1:.2f}", *cells])
    print("**What the rules would bring** (tokens a second against today's rule, where the windows of this log began; 95% intervals over its stretches of text)\n"); print(table(["rule", "tokens, drafts a window (eight, one)", *COST], rows))
    s = total(offered); win = share(s[1] / s[0], s[2] / s[0], s[3] / s[0])
    sure = interval(W, heads)
    print(f"**The share, over the places number 1 would offer: {win:.2f}" + (f" ({sure[0]:.2f} to {sure[1]:.2f}, 95%, from {sure[2]} stretches of text)" if sure else "") + ".** Under 0.3: stop; 0.3 to 0.5: number 2 first; above: number 1.")
    return win


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    first = []
    report(windows(sys.argv[1:], first), first)
