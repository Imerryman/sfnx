#!/usr/bin/env python3
"""drafter_split_times.py OFF ON: the two folders of drafter_split.sh. Off, R14 with R22, R21 (the drafter's experts over the cards), with R20 (its heads, too) and with R14: ms of a draft and of a window for each set of streams, the drafts kept, and
the cards' own limits. R21: a draft for two streams 0.6 ms shorter and for one 0.3; the drafts kept within 1%; stage 1 at most 20 resident experts fewer; 128 MiB free on every card. R20, against R21: a draft for two streams 0.4 ms
shorter, the drafts kept within 1%. Exit 1: a run is missing."""
import re
import sys
from pathlib import Path

from draft_times import read
from drafter_times import grouped


def arms(folder, side):
    """[(arm, run)] of a load"""
    lines, env = [f"lanes_decode set ARM={side}\n"], {}
    for line in (Path(folder) / "split.log").read_text(errors="replace").splitlines(keepends=True):
        lines.append(line)
        if m := re.match(r"lanes_decode set FNX_DS41_DRAFT_(HEADS|FAST)=(\S*)", line):
            env[m[1]] = m[2]
            on = [card for card, there in (("R21", side == "R21"), ("R20", env.get("HEADS") == "4"), ("R14", env.get("FAST") == "3"), ("R22", env.get("HEADS") == "2")) if there]
            lines.append(f"lanes_decode set ARM={'+'.join(on) or 'off'}\n")
    return [(r["on"], r) for r in read(lines, "ARM") + grouped(lines)]


def residents(folder):
    return {int(c): int(n) for c, n in re.findall(r"budget: card (\d+) VRAM .*? \+ (\d+) resident experts", (Path(folder) / "split.err").read_text(errors="replace"))}


def least_free(folder):
    """MiB: a card's memory less the most that nvidia-smi saw in use"""
    total = {int(c): int(n) for c, n in re.findall(r"budget: card (\d+) VRAM .*?free now \d+ of (\d+) MiB", (Path(folder) / "split.err").read_text(errors="replace"))}
    used = {}
    for line in (Path(folder) / "gpu.csv").read_text(errors="replace").splitlines()[1:]:
        x = line.split(",")
        used.setdefault(x[1], []).append(int(x[5]))
    # (nvidia-smi's numbers are not the engine's: a card's two sizes are far enough apart to match them by the tightest of each)
    big, small = ([max(v) for v in used.values() if (max(v) > 16384) == want] for want in (True, False))
    return min([max(total.values()) - x for x in big] + [min(total.values()) - x for x in small]) if total and used else None


def main(off, on):
    runs = arms(off, "off") + arms(on, "R21")
    names, all_arms = list(dict.fromkeys(r["name"] for _, r in runs)), ("off", "R14+R22", "R21", "R21+R20", "R21+R20+R14")
    got = {(a, n): [r for b, r in runs if a == b and r["name"] == n] for a in all_arms for n in names}
    lost = not names or any(len(v) != 2 or not all(r["draft"] for r in v) for v in got.values())
    lanes = {r["name"]: r["lanes"] for _, r in runs}
    mean = lambda rs, k: sum(r[k] or 0 for r in rs) / max(len(rs), 1)
    print(f"  {'streams':30s} {'arm':11s} {'draft ms':>12s} {'less off':>8s} {'cycle ms':>14s} {'less off':>8s} {'windows':>9s} {'tok/s':>7s} {'kept':>14s}")
    for n in names:
        for a in all_arms:
            v, was = got[a, n], got["off", n]
            both = lambda k, f="{:.2f}": "/".join(f.format(r[k] or 0) for r in v)
            print(f"  {n:30s} {a:11s} {both('draft'):>12s} {mean(v, 'draft') - mean(was, 'draft'):+8.2f} {both('ms'):>14s} {mean(v, 'ms') - mean(was, 'ms'):+8.2f} {both('windows', '{}'):>9s} {mean(v, 'tps'):7.1f} {both('kept', '{}'):>7s} of {both('offered', '{}')}")

    def less(a, b, count):
        of = [n for n in names if lanes[n] == count]
        return sum(mean(got[a, n], "draft") - mean(got[b, n], "draft") for n in of) / max(len(of), 1)

    def share(a):
        v = [r for (b, _), rs in got.items() if a == b for r in rs]
        return sum(r["kept"] for r in v) / max(sum(r["offered"] for r in v), 1)

    said = [("R21: a draft for two streams", less("R21", "off", 2), -0.6, "ms"), ("R21: a draft for one stream", less("R21", "off", 1), -0.3, "ms"), ("R20 on R21: a draft for two streams", less("R21+R20", "R21", 2), -0.4, "ms")]
    for what, x, most, unit in said:
        print(f"  limit {what} {x:+.2f} {unit}, limit {most:+.2f}: {'yes' if x <= most else 'NO'}")
    for what, a, b in (("R21", "R21", "off"), ("R20 on R21", "R21+R20", "R21")):
        x = 100 * (share(a) - share(b))
        print(f"  limit {what}: of the drafts offered {100 * share(a):.1f}% kept, {x:+.1f} points, limit 1: {'yes' if abs(x) <= 1 else 'NO'} (texts may differ between two loads: --replay is the exact comparison)")
    was, now, free = residents(off), residents(on), least_free(on)
    few = min((now[c] - was[c] for c in was if c >= 4), default=None) if set(was) == set(now) else None
    lost |= few is None or free is None
    if few is not None:
        print(f"  limit R21, with room for R20: stage 1 has {min(v for c, v in now.items() if c >= 4)} resident experts, {few:+d}, limit -20: {'yes' if few >= -20 else 'NO'}")
    if free is not None:
        print(f"  limit R21: {free} MiB free at the least on any card, limit 128: {'yes' if free >= 128 else 'NO'}")
    return int(lost)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
