#!/usr/bin/env python3
"""What the tables of polyglot_metrics.py say, as Markdown: python3 polyglot_report.py TABLES RUN[=NAME] [RUN[=NAME]...] [--old NAME=DIR...]

RUN: a run's name in TABLES; more than one are set beside each other on the exercises all of them have done. --old: runs that only left aider's own result files
(LANG/exercises/practice/NAME/.aider.results.json), for the scores. Standard library only."""
import json, math, statistics as st, sys
from pathlib import Path
from polyglot_tests import tries

T, args = Path(sys.argv[1]), sys.argv[2:]
old = dict(a.split("=", 1) for a in args[args.index("--old") + 1:]) if "--old" in args else {}
runs = {(a.split("=", 1) + [a])[1] if "=" in a else a: a.split("=", 1)[0] for a in (args[:args.index("--old")] if "--old" in args else args)}
load = lambda r, t: [json.loads(l) for l in open(T / f"{r}.{t}.jsonl")]
E = {n: {x["ex"]: x for x in load(r, "exercises")} for n, r in runs.items()}
R = {n: [x for x in load(r, "requests") if not x.get("broken_off")] for n, r in runs.items()}
I = {n: load(r, "intervals") for n, r in runs.items()}
for n, d in old.items():
    E[n] = {}
    for f in Path(d).glob("*/exercises/practice/*/.aider.results.json"):
        r = json.loads(f.read_text())
        h = f.parent / ".aider.chat.history.md"
        if r.get("tests_outcomes"): E[n][f"{f.parts[-5]}/{f.parts[-2]}"] = dict(tests=tries(f.parts[-5], h.read_text(errors="replace")) if h.exists() else [], ex=f"{f.parts[-5]}/{f.parts[-2]}", lang=f.parts[-5], passed_first=bool(r["tests_outcomes"][0]), passed=any(r["tests_outcomes"]), tokens=r.get("completion_tokens"), model_s=r.get("duration"),
                                                                       malformed_edits=r.get("num_malformed_responses"), test_timeouts=r.get("test_timeouts"))
same = sorted(set.intersection(*(set(x) for x in E.values())))
pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
q = lambda v, p: sorted(v)[round(p * (len(v) - 1))] if v else None


def wilson(k, n, z=1.96):
    if not n: return "-"
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * (c - h):.0f} to {100 * (c + h):.0f}"


def middle(v, most=False): return f"{st.median(v):.0f}, {st.mean(v):.0f}" + (f", {q(v, .9):.0f}" if most else "")


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows: print("| " + " | ".join("-" if x is None else str(x) for x in r) + " |")
    print()


def pairs(a, b, key):   # right only in a, right only in b, McNemar's exact p, the difference and its interval
    x, y = sum(E[a][e][key] and not E[b][e][key] for e in same), sum(E[b][e][key] and not E[a][e][key] for e in same)
    m, n = x + y, len(same)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(x, y) + 1)) / 2 ** m) if m else 1.0
    d, h = (x - y) / n, 1.96 * math.sqrt(max(m - (x - y) ** 2 / n, 1)) / n
    return x, y, f"{100 * d:+.1f} points ({100 * (d - h):+.0f} to {100 * (d + h):+.0f})", f"{p:.2g}"


def two(x, y, w):   # least squares: w = a x + b y, a request with four times the tokens counting twice as much
    x, y, w = zip(*((i / math.sqrt(i + j), j / math.sqrt(i + j), k / math.sqrt(i + j)) for i, j, k in zip(x, y, w)))
    sxx, syy, sxy, sxw, syw = sum(i * i for i in x), sum(i * i for i in y), sum(i * j for i, j in zip(x, y)), sum(i * j for i, j in zip(x, w)), sum(i * j for i, j in zip(y, w))
    d = sxx * syy - sxy * sxy
    return ((sxw * syy - syw * sxy) / d, (syw * sxx - sxw * sxy) / d) if d else (None, None)


names, everything = list(E), same
langs = sorted({e.split("/")[0] for e in everything})
print("## Scores\n")
for title, same in (("all exercises", everything), ("without C++", [e for e in everything if not e.startswith("cpp/")]), ("C++ alone", [e for e in everything if e.startswith("cpp/")])):
    if not same or title != "all exercises" and len(same) == len(everything): continue
    print(f"**{title[0].upper()}{title[1:]}: the {len(same)} that all of them have done.**\n")
    share = lambda x, key: f"{(k := sum(x[e][key] for e in same))} ({pct(k, len(same))}; {wilson(k, len(same))})"
    table(["", *E], [[t, *(f(E[n]) for n in E)] for t, f in (
        ("right on the first try", lambda x: share(x, "passed_first")),
        ("right within two", lambda x: share(x, "passed")),
        ("tokens an exercise: median, mean, nine in ten within", lambda x: middle([x[e]["tokens"] or 0 for e in same], True)),
        ("the model's seconds an exercise: median, mean", lambda x: middle([x[e]["model_s"] or 0 for e in same])),
        ("edits it could not read; tests timed out", lambda x: f"{sum(x[e]['malformed_edits'] or 0 for e in same)}; {sum(x[e]['test_timeouts'] or 0 for e in same)}"))])
    if len(names) > 1:
        table(["", "right only here", "right only there", "difference", "p"], [[f"{a} against {b}, {t}", *pairs(a, b, k)] for i, a in enumerate(names) for b in names[i + 1:] for t, k in (("first try", "passed_first"), ("within two", "passed"))])
same = everything
table(["within two, by language", *names], [[f"{l} ({sum(e.startswith(l + '/') for e in same)})", *(sum(E[n][e]["passed"] for e in same if e.startswith(l + "/")) for n in names)] for l in langs])


def left(x):   # how a try that ended wrong ended: what its tests said last
    t = (x.get("tests") or [dict(end="?")])[-1]
    return "wording" if t["end"] == "tests" and t["wording"] == t["failed"] else "few" if t["end"] == "tests" and t["of"] and t["failed"] <= t["of"] / 4 else t["end"]


wrong = {n: [left(E[n][e]) for e in same if not E[n][e]["passed"]] for n in names}
if any(wrong.values()):
    table(["wrong after two tries: what the tests said last", *names], [[t, *(sum(x in k for x in wrong[n]) for n in names)] for t, k in (
        ("wrong in all", ("wording", "few", "tests", "compile", "timeout", "?")), ("did not compile", ("compile",)), ("only the exact wording of an exception, which the tests show a try later than the rest", ("wording",)),
        ("a quarter of the tests or fewer", ("few",)), ("more of them, or the output does not say how many there are", ("tests",)), ("ran out of time, or not understood", ("timeout", "?")))])

for n in runs:
    rs, ex, iv = [r for r in R[n] if r["tokens"] is not None and r["ex"] in E[n]], list(E[n].values()), [i for i in I[n] if i["windows"]]
    print(f"## {n}: where the time goes\n")
    wall, first, think = sum(x["wall_s"] for x in ex), sum(r["first_word_s"] or 0 for r in rs), sum(r["thinking_s"] or 0 for r in rs)
    write = sum((r["write_s"] or 0) - (r["thinking_s"] or 0) for r in rs)
    summ = sum(r["end"] - r["start"] for r in rs if r["kind"] == "summary")
    whole = first + think + write
    print(f"{len(ex)} exercises, {wall / 3600:.1f} hours of a worker's time; the server worked {whole / 3600:.1f} hours of streams on {len(rs)} requests.\n")
    table(["of the streams' time", "hours", "share"], [[t, f"{v / 3600:.2f}", pct(v, whole)] for t, v in (("reading, until the first word", first), ("thinking", think), ("answering", write))] + [["(of all that, Aider's summaries of its own history)", f"{summ / 3600:.2f}", pct(summ, whole)]])
    kinds = {"first": "first request of an exercise", "lint": "what Aider's lint step reports", "edit": "an edit that did not fit", "tests": "failed tests (second try)", "summary": "summary of the history", None: "not known"}
    table(["request", "number", "tokens, mean", "of them thinking", "hours", "share of the time"], [[t, len(k), f"{st.mean(r['tokens'] for r in k):.0f}", pct(sum(r["thinking"] for r in k), sum(r["tokens"] for r in k)), f"{(s := sum(r['end'] - r['start'] for r in k)) / 3600:.2f}", pct(s, whole)]
                                                                                                     for key, t in kinds.items() if (k := [r for r in rs if r["kind"] == key])])
    print(f"## {n}: speed and drafts\n")
    good = [r for r in rs if r["windows"] and r["windows"] > 20 and r["thinking_s"] is not None]
    if good:
        a, b = two([r["thinking"] for r in good], [r["answer"] for r in good], [r["windows"] for r in good])
        speed = lambda k, s: sum(k) / max(1, sum(s))
        rows = [["thinking", f"{1 / a - 1:.2f}" if a else None, f"{speed([r['thinking'] for r in good], [r['thinking_s'] for r in good]):.0f}"], ["answers", f"{1 / b - 1:.2f}" if b else None, f"{speed([r['answer'] for r in good], [r['write_s'] - r['thinking_s'] for r in good]):.0f}"]]
        for l in langs:
            g = [r for r in good if r["ex"].startswith(l + "/") and r["kind"] != "summary" and r["answer"] > 50]
            if len(g) < 8: continue
            x, y = two([r["thinking"] for r in g], [r["answer"] for r in g], [r["windows"] for r in g])
            if y and y > 0: rows.append([f"answers in {l}", f"{1 / y - 1:.2f}", f"{speed([r['answer'] for r in g], [r['write_s'] - r['thinking_s'] for r in g]):.0f}"])
        table(["text", "drafts kept a window", "tokens a second, a stream"], rows)
        w, d, k = (sum(r[x] for r in good) for x in ("windows", "drafts", "kept"))
        look = [r for r in good if r.get("alone_windows")]
        print(f"All of it: {w} windows, {d / w:.2f} drafts offered a window, {k / w:.2f} kept ({pct(k, d)}). Alone on the engine: {pct(sum(r.get('alone_tokens') or 0 for r in good), sum(r['tokens'] for r in good))} of the tokens"
              + (f", {pct(sum(r['lookup_windows'] or 0 for r in look), sum(r['alone_windows'] for r in look))} of those windows with lookup drafts" if look else "") + ".\n")
    read, again = sum(r["read"] or 0 for r in rs), sum(r.get("read_again") or 0 for r in rs)
    p = [r["longest_pause_s"] for r in rs if r["longest_pause_s"] is not None]
    print(f"Prompts: {sum(r['prompt'] or 0 for r in rs)} tokens, {pct(sum(r['held'] or 0 for r in rs), sum(r['prompt'] or 0 for r in rs))} of them held, {read} read ({read / max(1, sum(r['read_s'] or 0 for r in rs)):.0f} a second), {again} of those a second time. "
          f"Writing beside another request's read: {pct(sum(r['beside_read_s'] for r in rs), think + write)} of the writing time. Longest pause inside a reply: over 2 s in {pct(sum(x > 2 for x in p), len(p))} of the requests, over 10 s in {pct(sum(x > 10 for x in p), len(p))}, at most {max(p, default=0):.0f} s. "
          f"Thinking ended by the server: {sum(r['thinking_cut'] for r in rs)} times.\n")
    if iv and iv[0].get("stage0"):
        s = sum(i["end"] - i["start"] for i in iv)
        mean = lambda f: sum(f(i) * (i["end"] - i["start"]) for i in iv) / s
        table(["the engine, by its own clock", "compute", "waits for the CPU", "draft", "waits for the other stage", "idle"], [[t, *(f"{mean(lambda i: i[g].get(k, 0)):.0f}%" for k in ("compute", "wait_cpu", "draft", "wait_other_stage", "idle"))] for t, g in (("first stage", "stage0"), ("second stage", "stage1"))])
        cold = [i for i in iv if i["cold_a_window"] is not None]
        w = sum(i["windows"] for i in cold) or 1
        print(f"CPU pool at work {mean(lambda i: i['pool_busy_pct']):.0f}% of the time; {sum(i['cold_a_window'] * i['windows'] for i in cold) / w:.0f} cold experts asked for a window, {sum(i['moves'] for i in cold) / w:.1f} experts moved a window; a pass {mean(lambda i: i['pass_ms'][0]):.0f} and {mean(lambda i: i['pass_ms'][1]):.0f} ms.\n")
    print(f"## {n}: the ten slowest exercises\n")
    rows = []
    for x in sorted(ex, key=lambda x: -x["wall_s"])[:10]:
        why = [f"{x['tokens']} tokens, {pct(x['thinking'], x['thinking'] + x['answer'])} thinking"]
        if x["lint_rounds"]: why.append(f"{x['lint_rounds']} rounds over Aider's lint reports ({sum(r['tokens'] for r in rs if r['ex'] == x['ex'] and r['kind'] == 'lint')} tokens)")
        if x["edit_rounds"]: why.append(f"{x['edit_rounds']} edits that did not fit")
        if x["thinking_cut"]: why.append(f"thinking ended by the server {x['thinking_cut']} times")
        if x["else_s"] > 60: why.append(f"{x['else_s']:.0f} s of tests")
        rows.append([x["ex"], "right" if x["passed_first"] else "right, second try" if x["passed"] else "wrong", f"{x['wall_s'] / 60:.0f} min", "; ".join(why)])
    table(["exercise", "", "time", "why"], rows)
