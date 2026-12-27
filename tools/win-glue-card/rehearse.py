"""No cards: the driver against an engine that only talks like one, and the rule against figures made for it."""
import json
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import card


def talks():
    """An engine whose windows take 0.4 ms less with the switch on (WRONG=words: other words then; =bits: not that many rows twice)"""
    import os
    wrong, on, twice, rows, given, asked, ticket, clock = os.environ.get("WRONG", ""), False, False, 0, None, {}, 0, 0.0
    print("READY\nINFO numbers=1", flush=True)
    import select
    buf = ""
    while True:
        ready = select.select([0], [], [], 0 if asked else None)[0]
        if ready:
            more = os.read(0, 1 << 20).decode()
            if not more:
                return
            buf += more
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            f = line.split()
            if f[0] == "QUIT":
                return
            if f[0].startswith("LAB"):
                if asked:
                    print("ERR not idle", flush=True)
                if f[0] == "LABSET" and f[1] == card.SWITCH:
                    on = f[2] == "1"
                if f[0] == "LABSET" and f[1] == "FNX_LAB_TOP_TWICE":
                    twice = f[2] == "1"
                if f[0] == "LABGIVE":
                    given = {x.split()[0]: [int(t) for t in x.split()[3].split(",")] for x in Path(f[1]).read_text().splitlines()}
                print(f[0], rows, flush=True)
            if f[0] == "BGEN":
                slot, n = int(f[1]), int(f[2])
                ids = [int(t) for t in f[-1].split(",")]
                if given is None:
                    r = random.Random(sum(ids) + (on and wrong == "words"))
                    words = [r.randrange(2000) for _ in range(n)]
                elif card.key(ids) in given:
                    words = given[card.key(ids)]
                else:
                    print("ERR the prompt is not in the file", flush=True)
                    return
                asked[slot] = [words, 0, int(re.search(r"number=(\d+)", line)[1]), time.monotonic() + len(ids) * 1e-6]
        if asked:
            ticket += 1
            took = 0.0018 * (0.96 if on else 1)
            time.sleep(took)
            clock += 16.0
            print(f"LABW {ticket} 2 6 {clock:.3f} {clock + 10:.3f} {clock + 12:.3f} {clock + 23 + 0.4 * on:.3f}", file=sys.stderr, flush=True)
            for slot, a in list(asked.items()):
                if time.monotonic() < a[3]:
                    continue
                rows += 4 * (twice and wrong != "bits")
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
                writers=[dict(prompt=[0, *(r.randrange(1000) for _ in range(600))], words=[r.randrange(1000) for _ in range(450)]) for _ in range(6)])


def drive(wrong):
    import os
    with tempfile.TemporaryDirectory() as d:
        engine = card.Engine([sys.executable, __file__, "talks"], {**os.environ, "WRONG": wrong}, ".", f"{d}/engine.log")
        try:
            word = card.run(engine, words(), Path(d))
        finally:
            engine.close()
        rows = [json.loads(x) for x in (Path(d) / "passes.jsonl").read_text().splitlines()]
        assert not (Path(d) / "replies.txt").exists() and len(rows) == 4 * (2 * card.PAIRS + 1), len(rows)
        assert all(len(r["reads_ms"]) == 2 for r in rows if r["case"] == "4-read") and all(r["gap_ms"] for r in rows)
        order = [r["on"] for r in rows if r["case"] == "4"]
        assert order == [1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1], order
        return word


def rule():
    def pairs(gain, scatter=0.0, reads=0.0, n=card.PAIRS, only=None):
        out = {}
        for i, case in enumerate(card.CASES):
            r, out[case] = random.Random(i), []
            for k in range(n):
                off = 4.0 * (1 + scatter / 100 * (-1) ** k)
                g = gain if only in (None, case) else -2.0
                out[case].append({"off": dict(ms_a_word=off, gap_ms=5.0, reads_ms=[1000.0]), "on": dict(ms_a_word=off * (1 + (g + r.uniform(-.1, .1)) / 100), gap_ms=4.6, reads_ms=[1000.0 * (1 + reads / 100)])})
        return out
    say = card.verdict
    for want, got in (("PASS", say(True, True, 900, pairs(-2.0))), ("FAIL", say(False, True, 900, pairs(-2.0))), ("INCONCLUSIVE", say(False, False, 900, pairs(-2.0))), ("INCONCLUSIVE", say(True, True, 20, pairs(-2.0))),
                      ("FAIL", say(True, True, 900, pairs(-0.5, only="4"))), ("FAIL", say(True, True, 900, pairs(-0.5, only="6"))), ("PASS", say(True, True, 900, pairs(0.0, only="2"))), ("FAIL", say(True, True, 900, pairs(1.0, only="2"))),
                      ("FAIL", say(True, True, 900, pairs(1.0, only="4-read"))), ("FAIL", say(True, True, 900, pairs(-2.0, reads=8))), ("INCONCLUSIVE", say(True, True, 900, pairs(-2.0, scatter=3))),
                      ("INCONCLUSIVE", say(True, True, 900, pairs(-2.0, n=3))), ("PASS", say(True, True, 900, pairs(-2.0, n=4)))):
        assert got[0] == want, (want, got)


if __name__ == "__main__":
    if sys.argv[1:] == ["talks"]:
        talks()
    else:
        rule()
        assert drive("words") == "FAIL" and drive("bits") == "INCONCLUSIVE"
        got = drive("")
        assert got in ("PASS", "INCONCLUSIVE"), got   # (a build machine's clock may scatter)
        print("card check rehearsed: the rule's 13 cases, three runs")
