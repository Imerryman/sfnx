"""equal_rows.py BASE_RUN[,BASE_RUN] RUN...: two-stream labs (placement8.sh's folders) against the base loads at equal rows a window. Another rounding writes other texts, whose windows carry more or fewer drafts, and a window
with fewer rows is shorter without anything having got faster: 768 rows for the bulk read made it 1.7% shorter with 5% fewer rows, and tokens a second fell by 2%. A row costs what the base loads show from text to text."""
import json, statistics as st, sys
arms = lambda d: json.load(open(d + "/placement.json"))["arms"]
P, K = ("start", "later"), ("think", "prose", "code", "call")
def pick(A):
    out = {}
    for a in A:
        if a["pass"] in P: out.setdefault((a["pass"], a["kind"], json.dumps(a["texts"])), []).append(a)
    return {c: {k: st.mean(x[k] for x in v) for k in ("ms", "rows", "tok_s")} | dict(cold=st.mean(sum(x["cold"]) for x in v), wait=st.mean(sum(x["wait"]) for x in v)) for c, v in out.items()}
if len(sys.argv) < 3: sys.exit(__doc__)
base = [pick(arms(d)) for d in sys.argv[1].split(",")]
X = [(a["rows"], a["ms"]) for A in base for a in A.values()]; mx, my = (st.mean(x[i] for x in X) for i in (0, 1)); s = sum((x - mx) * (y - my) for x, y in X) / sum((x - mx) ** 2 for x, _ in X)
print(f"{len(base[0])} cases a load, {s:.2f} ms a row in the base loads")
def held(A, base):
    d = {c: {k: a[k] - st.mean(b[c][k] for b in base) for k in a} | dict(tok=a["tok_s"] / st.mean(b[c]["tok_s"] for b in base) - 1) for c, a in A.items() if c in base[0]}
    per = [{k: st.mean(v[k] for c, v in d.items() if c[:2] == (p, q)) for k in ("ms", "rows", "cold", "wait", "tok")} for p in P for q in K]
    m = {k: st.mean(x[k] for x in per) for k in per[0]}; e = [x["ms"] - s * x["rows"] for x in per]
    return (f"ms {m['ms']:+.2f}, rows {m['rows']:+.3f}, at equal rows {st.mean(e):+.2f} ms +- {1.96 * st.stdev(e) / len(e) ** .5:.2f}, cold experts {m['cold']:+.2f}, waits {m['wait']:+.2f} ms, "
            f"tokens a second {100 * m['tok']:+.1f}%; by case " + " ".join(f"{x:+.2f}" for x in e))
if len(base) > 1: print("the second base load against the first:", held(base[1], base[:1]))
for d in sys.argv[2:]: print(d.rstrip("/").split("/")[-1] + ":", held(pick(arms(d)), base))
