#!/usr/bin/env python3
"""The recorded replies of the exercises a Polyglot run got wrong, so that the same conversations can go on for a third and fourth try (polyglot_worker.py with GO_ON):

    polyglot_replies.py RUN POLYDIR TABLES PART...      -> POLYDIR/RUN.replies.jsonl: ex, n, kind, finish, content, reasoning, a line a reply, in the order of each conversation

TABLES: polyglot_metrics.py's folder, which says whose request was whose. PART: hold.sh's folders of the run (rec/texts.jsonl). The server's record leaves the middle out of a text of more than 65,536
characters; that comes out of the client's own log (POLYDIR/RUN.log), where aider prints every reply with its thinking; for all the others the two are compared. It stays on the box. Standard library only."""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

run, P, tables, parts = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), [Path(p) for p in sys.argv[4:]]
rows = lambda f: [json.loads(l) for l in open(f, errors="replace") if l.strip()]
text = {}
for p in parts: text.update((r["id"], r) for r in rows(p / "rec/texts.jsonl"))
wrong = {r["ex"]: r for r in rows(P / f"{run}.done.jsonl") if r.get("outcomes") and not any(r["outcomes"])}
mine = defaultdict(list)
for r in rows(tables / f"{run}.requests.jsonl"):
    if r["ex"] in wrong and not r["broken_off"] and r["kind"] != "summary": mine[r["ex"]].append(r)

log = (P / f"{run}.log").read_text(errors="replace")   # "► **THINKING**", the thinking, a rule, "► **ANSWER**", the answer; rich has wrapped it at a width of 80
bare = lambda t: "".join(t.split())
printed = defaultdict(list)
for m in re.finditer(r"► \*\*THINKING\*\*\n\n(.*?)\n\n-+\n► \*\*ANSWER\*\*\n", log, re.S): printed[bare(m[1][:2000])[:200]].append(m[1])


def unwrapped(t, width=80):   # a wrapped line keeps the space it was broken at, unless that lay beyond the width; tabs stay the spaces they were printed as
    L, out = t.split("\n"), ""
    for k, l in enumerate(L): out += l if l.endswith(" ") else l + " " if len(l) == width and k + 1 < len(L) and L[k + 1] else l + "\n" * (k + 1 < len(L))
    return out


GAP = re.compile(r"\n\n\[\.\.\. ([\d,]+) of [\d,]+ characters left out here \.\.\.\]\n\n")   # what the server's record says in the middle of a text over 65,536


def in_log(head, tail=""):   # the whole of a thinking whose beginning (and end) is known
    got = {t for t in printed.get(bare(head[:2000])[:200], []) if (b := bare(t)).startswith(bare(head)) and b.endswith(bare(tail))}
    return unwrapped(got.pop()) if len(got) == 1 else None


def middle(full, head, tail):   # between the head's last character and the tail's first, spaces not counted
    a, b, k, at = len(bare(head)), len(bare(full)) - len(bare(tail)), 0, [0, 0]
    for n, c in enumerate(full):
        if not c.isspace():
            k += 1
            if k == a: at[0] = n + 1
            if k == b: at[1] = n + 1
    return full[at[0]:at[1]]


out, seen, odd, lengths = [], Counter(), [], []
for ex, rs in sorted(mine.items()):
    folder = P / run / ex.split("/")[0] / "exercises/practice" / ex.split("/")[1]
    sent = len(re.findall(r"^> Tokens: ", (folder / ".aider.chat.history.md").read_text(errors="replace"), re.M))
    if sent != len(rs): odd.append(f"{ex}: aider's history has {sent} replies, the record {len(rs)}")
    for n, r in enumerate(sorted(rs, key=lambda r: r["start"])):
        t = text.get(r["id"])
        if t is None: odd.append(f"{ex}: reply {n} was not recorded"); continue
        said, thought = t["output"], t["reasoning"] or ""
        if len(said) >= 65536: odd.append(f"{ex}: reply {n}'s text was cut off by the record"); continue
        gap = GAP.search(thought); full = in_log(*((thought[:gap.start()], thought[gap.end():]) if gap else (thought,))) if thought else None
        if not thought: seen["none"] += 1
        elif not gap:   # whole: it says whether the log can be trusted for the others
            seen["the same in both" if full == thought.strip() else "not found in the log" if full is None else "the same but for spaces and line breaks" if bare(full) == bare(thought) else "different"] += 1
        elif full:
            m, want = middle(full, thought[:gap.start()], thought[gap.end():]), int(gap[1].replace(",", ""))
            thought = thought[:gap.start()] + m + thought[gap.end():]; seen["the middle from the log"] += 1; lengths.append(f"{len(m) - want:+d} of {want}")
        else: odd.append(f"{ex}: reply {n}'s thinking is cut off, and the log has no other"); continue
        out.append(dict(ex=ex, n=n, kind=r["kind"], finish=r.get("finish") or "stop", content=said, reasoning=thought))
bad = {o.split(":")[0] for o in odd}
with open(P / f"{run}.replies.jsonl", "w") as f:
    for r in out:
        if r["ex"] not in bad: f.write(json.dumps(r) + "\n")
print(f"{run}: {len(wrong)} exercises wrong, {len(wrong.keys() - bad)} of them with every reply ({sum(r['ex'] not in bad for r in out)}); thinking: {dict(seen)}")
if lengths: print("  characters more or fewer in those middles than the record left out: " + ", ".join(lengths))
for o in odd: print("  " + o)
for ex in wrong.keys() - mine.keys(): print(f"  {ex}: not in the tables")
sys.exit(1 if odd or wrong.keys() - mine.keys() else 0)
