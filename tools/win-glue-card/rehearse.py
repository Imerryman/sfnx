"""No cards: the driver against an engine that only talks like one, and the rules against figures made for them."""
import json
import os
import random
import re
import select
import sys
import tempfile
import time
from pathlib import Path

import card


def talks():
    """An engine whose windows take less time with the switch on. WRONG: words (others then), bits (too few rows compared), token (one given word is another), short (a read without its last word), silent (a read that is never
    answered with a word), exit (it does not end cleanly), sticks (nor at all); for a fault also deaf (it goes on), mute (it does not say why)"""
    wrong, on, twice, given, asked, ticket, clock, fault, calls = os.environ.get("WRONG", ""), False, False, None, {}, 0, 0.0, None, 0
    top = [0, 0, 0, 0]
    print("READY\nINFO numbers=1", flush=True)
    buf = ""
    while True:
        if select.select([0], [], [], 0 if asked else None)[0]:
            more = os.read(0, 1 << 20).decode()
            if not more:
                return 0
            buf += more
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            f = line.split()
            if f[0] == "QUIT":
                if wrong == "sticks":
                    time.sleep(60)
                return 1 if wrong == "exit" else 0
            if f[0].startswith("LAB"):
                if asked:
                    print("ERR not idle", flush=True)
                if f[0] == "LABSET" and f[1] == card.SWITCH:
                    on = f[2] == "1"
                if f[0] == "LABSET" and f[1] == "FNX_LAB_TOP_TWICE":
                    twice = f[2] == "1"
                if f[0] == "LABGIVE":
                    given = {x.split()[0]: [int(t) for t in x.split()[3].split(",")] for x in Path(f[1]).read_text().splitlines()}
                if f[0] == "LABFAULT":
                    fault = f[1]
                print(f[0], *top, flush=True)
            if f[0] == "BGEN":
                slot, n = int(f[1]), int(f[2])
                ids = [int(t) for t in f[-1].split(",")]
                if given is None:
                    r = random.Random(sum(ids) + (on and wrong == "words"))
                    words = [r.randrange(2000) for _ in range(n)]
                elif card.key(ids) in given:
                    words = list(given[card.key(ids)])
                    calls += 1
                    if wrong == "token" and calls == 40:
                        words[len(words) // 2] += 1
                    if wrong == "short" and len(words) == card.READ_WORDS:
                        words.pop()
                    if wrong == "silent" and len(words) == card.READ_WORDS:
                        words = []
                else:
                    print("ERR the prompt is not in the file", flush=True)
                    return 1
                asked[slot] = [words, 0, int(re.search(r"number=(\d+)", line)[1]), time.monotonic() + len(ids) * 1e-6]
        if asked:
            ticket += 1
            time.sleep(0.0018 * (0.95 if on else 1))
            clock += 16.0
            print(f"LABW {ticket} 2 6 {clock:.3f} {clock + 10:.3f} {clock + 12:.3f} {clock + 23 + 0.4 * on:.3f}", file=sys.stderr, flush=True)
            if fault and 4 in asked and wrong != "deaf":
                print(f"LABFAULT now: {fault}, window {ticket} on card 6, a prompt is read: 1", file=sys.stderr, flush=True)
                said = "the next window could not be queued behind the draft" + (": LABFAULT: graph launch refused" if fault == "throw" else " in time: it stands still")
                if fault == "stall":
                    time.sleep(1)
                if wrong != "mute":
                    print(said, file=sys.stderr, flush=True)
                if fault == "throw":
                    print("ERR " + said, flush=True)
                return 1
            for slot, a in list(asked.items()):
                if time.monotonic() < a[3]:
                    continue
                if on and twice:
                    top = [top[0] + 4, top[1] + 4 * (wrong != "bits"), top[2] + 3 * (wrong != "bits"), 0]
                for t in a[0][a[1]: a[1] + 6]:
                    print(f"BT {slot} {t} #{a[2]}")
                a[1] += 6
                if a[1] >= len(a[0]):
                    print(f"BDONE {slot} {len(a[0])} length 10 5 6 7 #{a[2]}")
                    del asked[slot]
            sys.stdout.flush()


def words():
    r = random.Random(5)
    return dict(short=[[0, *(r.randrange(1000) for _ in range(28))] for _ in range(6)], read=[r.randrange(1000) for _ in range(1200)],
                writers=[dict(prompt=[0, *(r.randrange(1000) for _ in range(600))], words=[r.randrange(2, 1000) for _ in range(450)]) for _ in range(6)])


def drive(mode, wrong="", files=None):
    """The whole program, as the host's script starts it: -> its exit code, its folder's candidate and what it said"""
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "words.json").write_text(json.dumps(words()))
        def file(name, size):
            (d / name).write_bytes(b"GGUF" + b"m" * (size - 4))
        for i in range(1, 7):   # (six parts of seven, as they are served)
            file(f"m-{i:05d}-of-00007.gguf", 100 + i)
        file("engram.gguf", 50), file("draft.gguf", 60)
        listed = dict(shards={f"m-{i:05d}-of-00007.gguf": 100 + i for i in range(1, 7)}, beside={"engram.gguf": 50, "draft.gguf": 60})
        (d / "files.json").write_text(json.dumps(listed))
        if files:
            files(d)
        (d / "profile.json").write_text(json.dumps(dict(args=["--native", str(d / "m-00001-of-00007.gguf"), "--batch", "10"], env={"FNX_DSPARK": str(d / "draft.gguf"), "FNX_DS41_ENGRAM": str(d / "engram.gguf")}, lib_dirs=["/none"])))
        exe = d / "engine"
        exe.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).resolve()} talks\n")
        exe.chmod(0o755)
        (d / "out").mkdir()
        p = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); import card; card.STALL_S = (0.5, 6); card.QUIT_S = 3; card.SCATTER = 50; sys.exit(card.main())",
                            mode, str(exe), str(d / "profile.json"), str(d / "words.json"), str(d / "out")], env={**os.environ, "WRONG": wrong, "CARD_FILES": str(d / "files.json")}, capture_output=True, text=True, timeout=100)
        name = d / "out/candidate.txt"
        word = name.read_text().strip() if name.exists() else None
        if files:   # (nothing has been started)
            assert p.returncode == 1 and word is None and not (d / "out/identity.json").exists() and not list((d / "out").glob("engine-*")), (p.returncode, word, p.stdout)
            return p.stderr
        what = json.loads((d / "out/identity.json").read_text())
        assert [m["bytes"] for m in what["models"]] == [101, 102, 103, 104, 105, 106, 50, 60] and len(what["words_sha256"]) == 64 and what["env"][card.SWITCH] == "0" and what["env"]["FNX_BLOCK_CONF"] == "0.6", what
        assert not (d / "out/replies.txt").exists() or word is None
        if mode == "check" and word:
            rows = [json.loads(x) for x in (d / "out/passes.jsonl").read_text().splitlines()]
            assert len(rows) == len(card.CASES) * (2 * card.PAIRS + 1), len(rows)
            assert [r["on"] for r in rows if r["case"] == "4"] == [1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]
        assert (p.returncode == 0) == (word == "PASS"), (p.returncode, word)
        return word, p.stdout + p.stderr


def rule():
    def one(ms, **more):
        return dict(ms_a_word=ms, gap_ms=5.0, reads_ms=[400.0, 600.0], wrong=[], **more)

    def pairs(gain, scatter=0.0, reads=0.0, n=card.PAIRS, only=None):
        out = {}
        for i, case in enumerate(card.CASES):
            r, out[case] = random.Random(i), []
            for k in range(n):
                off = 4.0 * (1 + scatter / 100 * (-1) ** k)
                g = gain if only in (None, case) else -2.0
                on = one(off * (1 + (g + r.uniform(-.1, .1)) / 100))
                on["reads_ms"] = [x * (1 + reads / 100) for x in on["reads_ms"]]
                out[case].append({"off": one(off), "on": on})
        return out

    def broken(change):
        p = pairs(-2.0)
        change(p)
        return p
    top, say = [900, 900, 400, 0], card.verdict
    cases = [("PASS", say(True, True, top, pairs(-2.0))), ("FAIL", say(False, True, top, pairs(-2.0))), ("INCONCLUSIVE", say(False, False, top, pairs(-2.0))),
             # the best words: too few rows, none with penalties, some that nobody compared, some the old way
             ("INCONCLUSIVE", say(True, True, [199, 199, 150, 0], pairs(-2.0))), ("INCONCLUSIVE", say(True, True, [900, 900, 0, 0], pairs(-2.0))), ("INCONCLUSIVE", say(True, True, [900, 500, 400, 0], pairs(-2.0))),
             ("INCONCLUSIVE", say(True, True, [0, 0, 0, 0], pairs(-2.0))), ("FAIL", say(True, True, [900, 900, 400, 6], pairs(-2.0))),
             ("FAIL", say(True, True, top, pairs(-0.5, only="4"))), ("FAIL", say(True, True, top, pairs(-0.5, only="6"))), ("PASS", say(True, True, top, pairs(0.0, only="2"))), ("FAIL", say(True, True, top, pairs(1.0, only="2"))),
             ("FAIL", say(True, True, top, pairs(1.0, only="4-read"))), ("PASS", say(True, True, top, pairs(0.5, only="4-served"))), ("FAIL", say(True, True, top, pairs(1.5, only="4-served"))),
             ("FAIL", say(True, True, top, pairs(-2.0, reads=8))), ("INCONCLUSIVE", say(True, True, top, pairs(-2.0, scatter=4))), ("INCONCLUSIVE", say(True, True, top, pairs(-2.0, n=3))), ("PASS", say(True, True, top, pairs(-2.0, n=4))),
             ("INCONCLUSIVE", say(True, True, top, broken(lambda p: p["6"][2]["on"].update(wrong=["a word"])))), ("INCONCLUSIVE", say(True, True, top, broken(lambda p: p["2"][0].pop("off")))),
             ("INCONCLUSIVE", say(True, True, top, broken(lambda p: p["4-read"][1]["off"].update(reads_ms=[400.0])))), ("INCONCLUSIVE", say(True, True, top, broken(lambda p: p.pop("4-served"))))]
    for want, got in cases:
        assert got[0] == want, (want, got)

    def raw(**change):
        got = {s: [(10 + 0.1 * i + 0.01 * s, 100 * s + i) for i in range(20)] for s in range(2)}
        r = dict(got=got, ends={s: dict(at=13.0, end="length", count=20, accepted=1, offered=2, rounds=3) for s in range(2)}, begun=10.8, gaps=[5.0], windows=9,
                 reads=[dict(asked=10.9, words=[7, 8, 9], at=[11.0, 11.1, 11.1], ended=11.1, end="length"), dict(asked=11.2, words=[6, 8, 9], at=[11.5, 11.6, 11.6], ended=11.6, end="length")])
        r.update(change)
        return r
    given, answers = [[100 * s + i for i in range(20)] for s in range(2)], [[7, 8, 9], [6, 8, 9]]

    def faults(**change):
        return card.measured(raw(**change), given, answers)["wrong"]
    good = card.measured(raw(), given, answers)
    assert not good["wrong"] and good["ms_a_word"] > 0 and [round(x) for x in good["reads_ms"]] == [100, 300], good
    first, second = raw()["reads"]
    other = raw()["got"]
    other[1][5] = (other[1][5][0], 9)
    bad = [dict(got=other), dict(got={0: raw()["got"][0], 1: raw()["got"][1][:-1]}), dict(ends={0: raw()["ends"][0]}), dict(ends={**raw()["ends"], 1: dict(raw()["ends"][1], end="stop")}), dict(ends={**raw()["ends"], 1: dict(raw()["ends"][1], count=19)}),
           dict(reads=[first]), dict(reads=[]), dict(reads=[first, dict(second, words=[], at=[])]), dict(reads=[first, dict(second, words=[6, 8], at=[11.5, 11.6])]), dict(reads=[first, dict(second, words=[7, 8, 9])]),
           dict(reads=[first, dict(second, end="cancel")]), dict(reads=[first, dict(second, ended=12.5)]), dict(reads=[dict(first, asked=10.1), second]), dict(reads=[dict(first, asked=11.0), second]), dict(gaps=[]), dict(begun=None)]
    for change in bad:
        assert faults(**change), change
    return len(cases) + len(bad) + 1


if __name__ == "__main__":
    if sys.argv[1:] == ["talks"]:
        sys.exit(talks())
    n = rule()
    from concurrent.futures import ThreadPoolExecutor
    runs = [("check", ""), ("check", "words"), ("check", "bits"), ("check", "token"), ("check", "short"), ("check", "silent"), ("check", "exit"), ("check", "sticks"), ("fault", ""), ("fault", "mute"), ("fault", "exit")]
    want = {("check", ""): ("PASS",), ("check", "words"): ("FAIL",), ("fault", ""): ("PASS",), ("fault", "mute"): ("FAIL",), ("fault", "exit"): ("PASS",)}
    with ThreadPoolExecutor(2) as pool:
        for run, (word, said) in zip(runs, pool.map(lambda r: drive(*r), runs)):
            # (a build machine's clock may cost the good run its interval, and never gives a broken one a PASS)
            allowed = want.get(run, ("INCONCLUSIVE", "FAIL")) + (("INCONCLUSIVE", "FAIL") if run == ("check", "") else ())
            assert word in allowed, (run, word, said[-3000:])
            print(run, word)
    broken = [(lambda d: (d / "m-00004-of-00007.gguf").unlink(), "is missing"), (lambda d: (d / "m-00006-of-00007.gguf").write_bytes(b"GGUF"), "4 bytes, not 106"), (lambda d: (d / "m-00007-of-00007.gguf").write_bytes(b"GGUF"), "not on the list"),
              (lambda d: (d / "engram.gguf").unlink(), "is missing"), (lambda d: (d / "draft.gguf").write_bytes(b"x" * 60), "is no GGUF"), (lambda d: (d / "m-00001-of-00007.gguf").rename(d / "gone"), "is missing")]
    for change, says in broken:
        said = drive("check", files=change)
        assert "not the served ones" in said and says in said, (says, said[-600:])
    print(f"model files: the served six of seven pass, {len(broken)} other sets are refused before anything starts")
    print(f"card check rehearsed: {n} cases of the rules, {len(runs)} runs")
