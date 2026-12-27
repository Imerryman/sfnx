#!/usr/bin/env python3
"""What the tests of a Polyglot exercise said, out of aider's own history of it (.aider.chat.history.md): tries(lang, text) gives one dict a try

    end       "right", "compile" (nothing ran), "tests", "timeout", or "?" for an output that is not understood
    failed    tests that failed, of: how many there are (null where the output does not say: go, and whatever did not compile)
    wording   of the failed ones, those that got an exception and only wanted other words in it: the test shows them once the right kind of exception is thrown, a try later than
              everything else

Alone: polyglot_tests.py DIR...    the tries of every exercise of a run that ended wrong. Standard library only."""
import re, sys
from pathlib import Path


def outputs(text):   # benchmark.py writes a test's output as a bare fence right after one of aider's own lines ("> Applied edit to ...")
    L, out, i = [l.rstrip() for l in text.splitlines()], [], 1
    while i < len(L):
        if L[i] == "```" and L[i - 1].startswith("> "):
            e = next((k for k in range(i + 1, len(L)) if L[k] == "```"), len(L))
            out.append(L[i + 1:e]); i = e
        i += 1
    return out


def one(lang, L):
    t = "\n".join(L)
    if "Tests timed out" in t: return dict(end="timeout", failed=None, of=None, wording=0)
    failed = of = None; wording = 0; broken = False
    if lang == "java":
        failed, right = sum(bool(re.search(r"\) FAILED$", l)) for l in L), sum(l.endswith(" PASSED") for l in L); of = failed + right
        wording, broken = sum("Expecting message to be" in l for l in L), "compileJava FAILED" in t or "compileTestJava FAILED" in t
    elif lang == "python":
        m = [l for l in L if re.match(r"=+ .*(passed|failed|error).* =+$", l)]
        if m: failed, right, bad = (sum(map(int, re.findall(rf"(\d+) {w}", m[-1]))) for w in ("failed", "passed", "errors?")); of, broken = failed + right, bool(bad)
        wording = sum(bool(re.match(r">.*exception\.args", l)) for l in L)
    elif lang == "go":
        failed, broken = sum(l.startswith("--- FAIL") for l in L), "build failed]" in t or "setup failed]" in t
        if not failed and not broken and re.search(r"^ok\s", t, re.M): failed = 0
        elif not failed and not broken: broken = "panic:" not in t and "FAIL" in t; failed = failed or None
    elif lang == "rust":
        r = re.findall(r"test result: \S+ (\d+) passed; (\d+) failed", t)
        if r: failed = sum(int(b) for _, b in r); of = failed + sum(int(a) for a, _ in r)
        broken = not r or "could not compile" in t
    elif lang == "javascript":
        m = [l for l in L if l.startswith("Tests: ")]
        if m: failed, of = (sum(map(int, re.findall(rf"(\d+) {w}", m[-1]))) for w in ("failed", "total"))
        broken = "Test suite failed to run" in t and not of
        wording = 0
    elif lang == "cpp":
        r = re.findall(r"test cases: +(\d+) \|(?: +(\d+) passed \|?)? *(?:(\d+) failed)?", t)
        if r: of, failed = int(r[-1][0]), int(r[-1][2] or 0)
        elif m := re.search(r"All tests passed \(.*?(\d+) test cases?\)", t): of, failed = int(m[1]), 0
        broken = not r and failed is None and bool(re.search(r"error:|Error \d", t))
    if broken: return dict(end="compile", failed=None, of=None, wording=0)
    if failed == 0: return dict(end="right", failed=0, of=of, wording=0)
    return dict(end="tests" if failed else "?", failed=failed, of=of or None, wording=min(wording, failed or 0))


def tries(lang, text): return [one(lang, x) for x in outputs(text)]


if __name__ == "__main__":
    import json
    from collections import Counter
    for d in sys.argv[1:]:
        c, odd = Counter(), []
        for f in sorted(Path(d).glob("*/exercises/practice/*/.aider.results.json")):
            o, lang = json.loads(f.read_text()).get("tests_outcomes") or [], f.parts[-5]
            h = f.parent / ".aider.chat.history.md"
            if not o or not h.exists(): continue
            t = tries(lang, h.read_text(errors="replace"))
            if [x["end"] == "right" for x in t] != o: odd.append((lang + "/" + f.parts[-2], o, [x["end"] for x in t]))
            if any(o): c[lang, "right"] += 1; continue
            x = t[-1] if t else dict(end="?", failed=None, of=None, wording=0)
            c[lang, x["end"] if not x["wording"] or x["wording"] < x["failed"] else "only the wording"] += 1
            print(f"  {lang}/{f.parts[-2]:28s} " + ";  ".join(y["end"] + (f" {y['failed']} of {y['of'] or '?'}" if y["failed"] else "") + (f", {y['wording']} for wording" if y["wording"] else "") for y in t))
        print(d, dict(c)); print("  outputs that do not agree with aider's verdict:", odd or "none")
