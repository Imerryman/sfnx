#!/usr/bin/env python3
"""row_prices.py LOG [NAME=VALUE...]: what a row of a window costs, for the batch planner, from a lab log with FNX_BDECODE_TIMES=1 (every window's rows and
ms, of the runs whose streams share their windows).

Each cut and number of cards has its own prices; the engine's own are those of six V100s at layer 27. Rows are compared within a run only: a text that keeps
few drafts has narrow windows and often the colder experts too, and over all runs its two rows can cost more than another's three. Least squares for each
row more up to the sixth and each past it, beside a level for every run; the first row is the levels' mean. Left out are windows that recorded a graph, each
run's first ten, which find their experts cold, what took half as long again as is usual for its width, and the runs the log made under other settings than
NAME=VALUE. Prints the three numbers, those of each run, and the line for FNX_DS41_BATCH_VERIFY_MS."""
import re
import statistics
import sys

KNEE, WIDTHS = 6, 16


def runs(path, wanted):
    out, now = [], {}
    for line in open(path, errors="replace"):
        if m := re.match(r"lanes_decode set (\w+)=(.*)", line): now[m[1]] = m[2].strip()
        elif (m := re.match(r"lanes_decode times (\S+):(.*)", line)) and all(now.get(k, v) == v for k, v in wanted.items()):
            run = [(int(rows), float(ms)) for rows, ms, graph in re.findall(r"(\d+):([\d.]+)(c?)", m[2])[10:] if not graph]
            usual = {t: statistics.median(ms for u, ms in run if u == t) for t in {t for t, _ in run}}
            run = [(t, ms) for t, ms in run if ms < 1.5 * usual[t]]
            if len({t for t, _ in run}) > 1: out.append((m[1], run))
    return out


def fit(all_runs):
    """[the first row, each more up to KNEE, each past it]; without a wider window the last is as the one before"""
    level, a = [], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    x = lambda t: (min(t, KNEE) - 1.0, max(0.0, t - KNEE))
    for _, run in all_runs:
        mean = [statistics.fmean(x(t)[i] for t, _ in run) for i in (0, 1)] + [statistics.fmean(ms for _, ms in run)]
        level.append((len(run), mean))
        for t, ms in run:
            d = [x(t)[0] - mean[0], x(t)[1] - mean[1], ms - mean[2]]
            for i in (0, 1):
                for j in range(3): a[i][j] += d[i] * d[j]
    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    if a[0][0] < 1e-9: low = high = a[1][2] / a[1][1]   # (nor with one that is not)
    elif a[1][1] < 1e-9 or abs(det) < 1e-9: low = high = a[0][2] / a[0][0]
    else: low, high = (a[0][2] * a[1][1] - a[0][1] * a[1][2]) / det, (a[0][0] * a[1][2] - a[1][0] * a[0][2]) / det
    first = sum(n * (m[2] - low * m[0] - high * m[1]) for n, m in level) / sum(n for n, _ in level)
    return first, low, high


def main():
    all_runs = runs(sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]))
    n = sum(len(r) for _, r in all_runs)
    if n < 50: raise SystemExit(f"row_prices: {n} windows, too few (FNX_BDECODE_TIMES=1?)")
    first, low, high = fit(all_runs)
    widest = max(t for _, r in all_runs for t, _ in r)
    print(f"{n} windows of {len(all_runs)} runs: {first:.1f} ms with one row, {low:.2f} for each more" + (f", {high:.2f} past the {KNEE}th" if widest > KNEE else f" (none was wider than {widest} rows)"))
    for name, run in all_runs:   # each text has its own, by how many experts a row of it asks the CPU for
        print("  {:24} {:4d} windows: {:5.1f}, {:5.2f}, {:5.2f}".format(name.split("/")[-1][:24], len(run), *fit([(name, run)])))
    print("FNX_DS41_BATCH_VERIFY_MS=" + ",".join(f"{first + low * (min(t, KNEE) - 1) + high * max(0, t - KNEE):.1f}" for t in range(1, WIDTHS + 1)))


if __name__ == "__main__": main()
