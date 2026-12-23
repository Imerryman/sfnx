"""What llama.cpp's record of a run says (llama-record.patch writes it): the speeds, the experts' coverage, the drafts kept by depth, the time of a pass.

    python3 serve/flash/picks.py record.bin results.jsonl ids.json [--rows OUT.json]

Coverage: the share of a text's picks that falls on the hottest 43% or 72% of each layer's experts, ranked three ways: on the text itself (flatters),
on the other text of its kind (or a long text's other half), and on every other text of the run (what a profile gives). --rows writes the kept rows' picks
for the simulator. A prompt that ends behind an empty thought does not keep Flash from thinking: it may write its answer, close the thought and write the answer
again, word for word. That second copy has easy drafts and the same picks, so a text ends there. Only the standard library is used."""
import json, struct, sys
from array import array
from collections import defaultdict
from pathlib import Path

UBATCH, PICKS = 0x54414255, 0x4b434950
SHARES, EXPERTS, CLOSE = (0.43, 0.72), 512, 35   # CLOSE: the token [/THINK]


def read(path):
    """[draft?, picks?, start in us, rows as (token, position, sequence), {layer: experts of row 0, of row 1, ...}] for each ubatch"""
    b, at, out = Path(path).read_bytes(), 0, []
    while at + 16 <= len(b):
        magic, a, c, d = struct.unpack_from("<4I", b, at); at += 16
        if magic == UBATCH:
            if at + 8 + 12 * a > len(b): break   # cut off while it was written
            start, = struct.unpack_from("<q", b, at)
            r = struct.unpack_from(f"<{3 * a}i", b, at + 8); at += 8 + 12 * a
            out.append((bool(c), bool(d), start, [r[i:i + 3] for i in range(0, 3 * a, 3)], {}))
        elif magic == PICKS:
            if at + 2 * c * d > len(b): break
            p = array("H"); p.frombytes(b[at:at + 2 * c * d]); at += 2 * c * d
            assert c == len(out[-1][3]), f"layer {a}: {c} rows of picks for {len(out[-1][3])} rows"
            out[-1][4][a] = p
        else: raise SystemExit(f"{path}: not a record at byte {at - 16}")
    whole = max((len(u[4]) for u in out if not u[0]), default=0)
    if out and out[-1][1] and not out[-1][0] and len(out[-1][4]) < whole: out.pop()   # the server was stopped in the middle of it
    return out


def passes(rec):
    """the trunk's passes: llama.cpp cuts one whose sequences differ in length into several ubatches; a run of the draft block ends it"""
    out, new = [], True
    for draft, on, start, rows, picks in rec:
        if draft: new = True; continue
        if new: out.append((on, start, [], defaultdict(lambda: array("H"))))
        out[-1][2].extend(rows); new = False
        for l, p in picks.items(): out[-1][3][l].extend(p)
    return out


def counts(rows, layers):
    c = {l: [0] * EXPERTS for l in layers}
    for r in rows:
        for l in layers:
            for e in r[l]: c[l][e] += 1
    return c


def coverage(rank, test, share):
    """mean over the layers of the picks of `test` on the hottest `share` of experts by `rank`"""
    k, s = round(share * EXPERTS), 0.0
    for l, c in test.items():
        hot = sorted(range(EXPERTS), key=lambda e: -rank[l][e])[:k]
        s += sum(c[e] for e in hot) / sum(c)
    return s / len(test)


def add(*cs): return {l: [sum(x) for x in zip(*(c[l] for c in cs), strict=True)] for l in cs[0]}


def main():
    rec, ids = read(sys.argv[1]), json.loads(Path(sys.argv[3]).read_text())
    res = [json.loads(x) for x in Path(sys.argv[2]).read_text().splitlines()]
    trunk = passes(rec)
    print("measured by the server")
    for r in res:
        if r.get("error"): print(f"  {r['part']:6} {r.get('name', ''):9} {r['error']}"); continue
        if "read" in r: print(f"  {r['part']:6} {r['name']:9} read {r['read']:6} at {r['read_rate']:7.1f} rows/s in {r['read_s']:6.1f} s, wrote {r['wrote']:5} at {r['write_rate']:6.2f} tok/s",
                              f"{r['kept']} of {r['offered']} drafts kept" if r.get("offered") else "")
    print(f"\n{len(rec)} ubatches, {len(trunk)} passes of the trunk, {sum(on for on, *_ in trunk)} with picks")

    # the text each sequence holds: a new request starts its sequence again at position 0
    order = defaultdict(list)
    for r in sorted((r for r in res if r.get("name") and "start" in r), key=lambda r: r["start"]): order[r["slot"]].append(r)
    took, turn = defaultdict(int), {}
    offered, kept, gaps, final, last, both, over = defaultdict(int), defaultdict(int), defaultdict(list), defaultdict(dict), {}, [], {}
    for i, (_, start, all_rows, picks) in enumerate(trunk):
        by, two = defaultdict(list), {}
        for j, (tok, pos, seq) in enumerate(all_rows): by[seq].append((pos, tok, j))
        for seq, rows in by.items():
            if rows[0][0] == 0:   # a prompt begins with the start token; the server's own probe at its start does not
                turn[seq] = order[seq][took[seq]] if rows[0][1] == 1 and took[seq] < len(order[seq]) else None
                took[seq] += rows[0][1] == 1; last.pop(seq, None)
            if turn.get(seq) is None: continue
            t = turn[seq]; name, part, n = t["name"], t["part"], len(ids[t["name"]])
            if seq in last:   # what the pass before this one kept: the positions this one goes on from
                p0, toks = last.pop(seq); again, m = rows[0][0] == p0, len(toks)
                k = len(rows) - 2 if again else min(rows[0][0] - p0 - 1, m)   # again: a build without rollback reads what it kept and the new token
                if ids[name][-1] == CLOSE and CLOSE in (new := [*toks[:k], rows[0][1]]): over.setdefault((part, name), p0 + 1 + new.index(CLOSE))
                for d in range(m):
                    if d <= k and (part, name) not in over: offered[part, name, d + 1] += 1; kept[part, name, d + 1] += d < k
            else: again = False
            if rows[0][0] >= n - 1 and len(rows) <= 4 and not again: last[seq] = (rows[0][0], [tok for _, tok, _ in rows[1:]])
            if picks and part == "picks":
                for pos, _, j in rows: final[name][pos] = {l: p[10 * j:10 * j + 10] for l, p in picks.items()}
            if part == "pair" and rows[0][0] >= n and len(rows) <= 4: two[seq] = rows[0][0]
            if part == "alone" and rows[0][0] >= n and i + 1 < len(trunk) and len(by) == 1: gaps[name].append((trunk[i + 1][1] - start) / 1e3)
        if len(two) == 2: both.append((start, two))
    print("\ntime from one pass to the next, one stream, picks not recorded")
    for n, g in gaps.items(): g = sorted(g[2:-1]); print(f"  {n:9} {len(g)} passes, median {g[len(g) // 2]:.1f} ms" if g else f"  {n}: too few")
    if len(both) > 2:   # the server's own rates of a pair include the time one of them reads or has ended
        (t0, a), (t1, b) = both[0], both[-1]
        print(f"two streams while both write: {sum(b[s] - a[s] for s in a) * 1e6 / (t1 - t0):.1f} tok/s together ({', '.join(f'{(b[s] - a[s]) * 1e6 / (t1 - t0):.1f}' for s in sorted(a))}), "
              f"{len(both)} passes of {(t1 - t0) / 1e3 / (len(both) - 1):.1f} ms")
    print("\ndrafts kept at depth 1, 2, 3 (of those whose earlier drafts stood)")
    for part in ("first", "alone", "pair", "read", "picks"):
        for k in ids:
            o = [offered[part, k, d] for d in (1, 2, 3)]
            if o[0]: print(f"  {part:6} {k:9}", "  ".join(f"{100 * kept[part, k, d + 1] / max(1, x):.0f}% of {x}" for d, x in enumerate(o)),
                           f"  tokens a pass {1 + sum(kept[part, k, d] for d in (1, 2, 3)) / o[0]:.2f}")
    for (part, name), p in over.items(): print(f"  {part} {name}: the answer again from token {p - len(ids[name])} on, left out here and below")
    if not final: return
    texts = {}   # name -> its kept rows; the agent's prompt in two halves
    for name, rows in final.items():
        n, ps = len(ids[name]), sorted(rows)
        if name == "agent_b": h = n // 2; texts["read 1st half"] = [rows[p] for p in ps if p < h]; texts["read 2nd half"] = [rows[p] for p in ps if h <= p < n]
        texts[name] = [rows[p] for p in ps if n <= p < over.get(("picks", name), 1 << 30)]
    texts = {n: r for n, r in texts.items() if len(r) >= 50}
    layers = sorted(l for l in next(iter(texts.values()))[0] if l < 52); C = {n: counts(r, layers) for n, r in texts.items()}
    other = {"lru": "toposort", "toposort": "lru", "letter": "plan", "plan": "letter", "read 1st half": "read 2nd half", "read 2nd half": "read 1st half"}
    print(f"\npicks on the hottest {' / '.join(f'{100 * s:.0f}%' for s in SHARES)} of experts, mean of {len(layers)} layers")
    print(f"  {'text':14} {'rows':>5}   ranked on itself   on its other half    on all other texts")
    for n, c in C.items():
        rest = [C[x] for x in C if x != n]
        show = lambda r: " / ".join(f"{100 * coverage(r, c, s):.1f}" for s in SHARES) if r else "-"
        print(f"  {n:14} {len(texts[n]):5}   {show(c):16}   {show(C.get(other.get(n))):16}   {show(add(*rest) if rest else None)}")
    if "--rows" in sys.argv:
        out = {n: [[list(r[l]) for l in layers] for r in rows] for n, rows in texts.items()}
        Path(sys.argv[sys.argv.index("--rows") + 1]).write_text(json.dumps(dict(layers=layers, texts=out)))


if __name__ == "__main__":
    main()
