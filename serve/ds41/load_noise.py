"""load_noise.py: how far two loads of one profile lie apart, phase by phase and by both counts, from today's pairs; then what a round with n loads a contestant can tell"""
import json, math, random, statistics as st, sys
from pathlib import Path
sys.path.insert(0, "serve")
import window_rate as W
PAIRS = {"none": ("runs/1224-092440-arm8-one-none", "runs/1224-124620-arm8-one-none2"), "opus": ("runs/1224-114409-arm8-one-opus", "runs/1224-123411-arm8-one-opus2"), "astra": ("runs/1224-115637-arm8-one-astra", "runs/1224-122123-arm8-one-astra2")}
if len(sys.argv) > 2: PAIRS["both"] = tuple(sys.argv[1:3])
import subprocess, re
def windows(phase):   # turns an hour at one common turn, every load by itself
    a = [f"{k}{i + 1}={r}" for k, v in PAIRS.items() for i, r in enumerate(v)]; out = subprocess.run([sys.executable, "-B", "serve/window_rate.py", "--arms", "--phases", phase, *a], capture_output=True, text=True).stdout
    return {m[1]: float(m[2]) for m in re.finditer(r"^\| (\w+) \| \d+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \| (\d+) \(", out, re.M)}
def turns(phase):
    a = [f"{k}{i + 1}={r}" for k, v in PAIRS.items() for i, r in enumerate(v)]; out = subprocess.run([sys.executable, "-B", "serve/turns_equal.py", *a, "150", "350", phase], capture_output=True, text=True).stdout
    return {m[1]: float(m[2]) for m in re.finditer(r"^\| \w+ \| (\w+) \| (\d+) \(", out, re.M)}
d = {}
for phase in ("two", "six"):
    for name, f in (("windows", windows), ("turns", turns)):
        v = f(phase); d[phase, name] = [100 * math.log(v[k + "1"] / v[k + "2"]) for k in PAIRS]
        print(phase, name, " ".join(f"{k} {x:+.1f}%" for k, x in zip(PAIRS, d[phase, name])), f"| one load is off by {st.sqrt(st.fmean(x * x for x in d[phase, name]) / 2) if hasattr(st, 'sqrt') else math.sqrt(st.fmean(x * x for x in d[phase, name]) / 2):.2f}% (standard deviation)")
one = [st.fmean((d["two", c][i] + d["six", c][i]) / 2 for c in ("windows", "turns")) for i in range(len(PAIRS))]   # a pair's difference in the score: the mean of both phases and both counts
s = math.sqrt(st.fmean(x * x for x in one) / 2); n = len(one); lo, hi = s * math.sqrt(n / 7.38 if n == 3 else n / 9.35 if n == 4 else 1), s * math.sqrt(n / 0.216 if n == 3 else n / 0.484 if n == 4 else 1)
allv = [x for v in d.values() for x in v]; s1 = math.sqrt(st.fmean(x * x for x in allv) / 2)
print(f"the score of one load (mean of two phases, two counts): pairs {' '.join('%+.1f' % x for x in one)}: off by {s:.2f}% (95%: {lo:.2f} to {hi:.2f}); a single phase and count {s1:.2f}%")
Q = lambda z: 0.5 * math.erfc(z / math.sqrt(2))
for sd in (s, s1 / math.sqrt(2)):
    print(f"if one load's score is off by {sd:.2f}%:")
    for k in (2, 3, 4, 6, 8): se = sd * math.sqrt(2 / k); print(f"  {k} loads each: two contestants differ by chance up to {1.96 * se:.1f}% (95%); a true 3% is seen in {100 * Q(1.96 - 3 / se):.0f}% of cases, 4% in {100 * Q(1.96 - 4 / se):.0f}%")
