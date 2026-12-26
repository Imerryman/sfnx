#!/usr/bin/env python3
"""serve_report.py RUN_DIR [FROM TO]: what a server went through while somebody else used it, from poly_record.py's record beside it (rec/requests.jsonl, rec/clock.json; figures only) and the engine's busy report: how many
requests ran at once, how long they waited for a first word, what was read and written, and what the stages and the cards did meanwhile. FROM, TO: HH:MM or HH:MM:SS in UTC. A read that gave way to a shorter one is told by the
server as if it had known its first parts from before: "read" is then too small, the time to the first word is right. The engine's own count of what it read, over the whole run, stands at the end. Markdown, standard library only."""
import calendar, json, re, sys, time
from pathlib import Path

from stage_share import KINDS, share, stretches

d = Path(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
R = [r for r in map(json.loads, open(d / "rec/requests.jsonl")) if r.get("started_at")]
for r in R: e = r.get("engine") or {}; r["a"], r["b"], r["e"] = r["started_at"], r["started_at"] + (r.get("queue_s") or 0) + (e.get("duration_s") or r.get("first_token_s") or 0), e
day = lambda t: calendar.timegm(time.strptime(time.strftime("%Y-%m-%d ", time.gmtime(R[0]["a"])) + (t + ":00" if t.count(":") == 1 else t), "%Y-%m-%d %H:%M:%S"))
lo, hi = (day(t) + 86400 * (day(t) < R[0]["a"] - 43200) for t in sys.argv[2:4]) if len(sys.argv) > 3 else (min(r["a"] for r in R), max(r["b"] for r in R))
R = [r for r in R if r["b"] > lo and r["a"] < hi]
q = lambda v, p: sorted(v)[round(p * (len(v) - 1))] if v else float("nan")
hm = lambda t: time.strftime("%H:%M:%S", time.gmtime(t))
good = [r for r in R if r["state"] == "completed" and r["e"].get("output_tokens") is not None]
read = lambda r: max(0, (r["e"].get("prompt_tokens") or 0) - (r["e"].get("reused") or 0))
print(f"{hm(lo)} to {hm(hi)} UTC, {(hi - lo) / 60:.0f} minutes: {len(R)} requests, {len(good)} completed" + "".join(f", {sum(r['state'] == s for r in R)} {s}" for s in sorted({r["state"] for r in R} - {"completed"})))
ev, n, last, at_once = sorted([(max(lo, r["a"]), 1) for r in R] + [(min(hi, r["b"]), -1) for r in R]), 0, lo, {}
for t, k in ev: at_once[n] = at_once.get(n, 0) + t - last; n += k; last = t
at_once[0] = at_once.get(0, 0) + hi - last
busy = hi - lo - at_once[0]
print("\n| Requests at once | " + " | ".join(str(k) for k in sorted(at_once)) + " |\n|---|" + "---|" * len(at_once) + "\n| of the time | " + " | ".join(f"{100 * at_once[k] / (hi - lo):.0f}%" for k in sorted(at_once)) + " |")
print("\n| | Requests | First word: half within | 19 in 20 within | The longest | Read, tokens (median) | Written (median) | Tokens a second while writing (median) |\n|---|---|---|---|---|---|---|---|")
for name, g in (("read under 256 tokens", [r for r in good if read(r) < 256]), ("256 to 3,999", [r for r in good if 256 <= read(r) < 4000]), ("4,000 and more", [r for r in good if read(r) >= 4000]), ("all", good)):
    if not g: continue
    f = [r["first_token_s"] for r in g if r.get("first_token_s") is not None]
    v = [r["e"]["output_tokens"] / r["e"]["decode_ms"] * 1e3 for r in g if (r["e"].get("decode_ms") or 0) > 500 and r["e"]["output_tokens"] > 16]
    print(f"| {name} | {len(g)} | {q(f, .5):.1f} s | {q(f, .95):.1f} s | {max(f, default=float('nan')):.1f} s | {q([read(r) for r in g], .5):,.0f} | {q([r['e']['output_tokens'] for r in g], .5):,.0f} | {q(v, .5):.0f} |")
print(f"\nIn all {sum(read(r) for r in good):,} tokens read (another {sum(r['e'].get('reused') or 0 for r in good):,} known from before) and {sum(r['e']['output_tokens'] for r in good):,} written, {sum(r['e']['output_tokens'] for r in good) / max(1, busy):.0f} a second while somebody was served; "
      f"longest context {max((r['e'].get('prompt_tokens') or 0) + (r['e'].get('output_tokens') or 0) for r in good):,} tokens.")
late = sorted((r for r in good if (r.get("first_token_s") or 0) > 10), key=lambda r: -r["first_token_s"])
print(f"\nFirst words after more than 10 s: {len(late)}" + ("; the longest: " + ", ".join(f"{hm(r['a'])} {r['first_token_s']:.0f} s with {read(r):,} tokens to read" for r in late[:6]) if late else ""))
rows = [int(x) for f in d.glob("*.engine.log") for x in re.findall(r"^ds41 bulk: (\d+) rows at", f.read_text(errors="replace"), re.M)]
print(f"\nThe engine's own count over the whole run: {sum(rows):,} tokens read in {len(rows)} pieces.")
clock = json.loads((d / "rec/clock.json").read_text())["wall_minus_monotonic"] if (d / "rec/clock.json").exists() else None
logs = sorted(d.glob("*.engine.log"))
if clock and logs:
    B = [(a + clock, b + clock, s, p) for a, b, s, p in stretches(logs[0])]
    mine = lambda k: [x for x in B if lo <= x[0] and x[1] <= hi and k(sum(min(x[1], r["b"]) - max(x[0], r["a"]) for r in R if r["b"] > x[0] and r["a"] < x[1]) / (x[1] - x[0]))]
    print("\n| Requests at once | Minutes | " + " | ".join(k.capitalize() for k in KINDS) + " | CPU pool |\n|---|---|" + "---|" * (len(KINDS) + 1))
    for name, k in (("one", lambda n: .5 <= n < 1.5), ("two", lambda n: 1.5 <= n < 2.5), ("three", lambda n: 2.5 <= n < 3.5), ("four and more", lambda n: n >= 3.5)):
        g = mine(k)
        if g: x = share(g); print(f"| {name} | {sum(b - a for a, b, *_ in g) / 60:.0f} | " + " | ".join(f"{x.get((0, c), 0):.0f}, {x.get((1, c), 0):.0f}" for c in KINDS) + f" | {x['pool']:.0f} |")
