"""hour_report.py on made-up hours: each cause of a pause, and each way an hour can be not good."""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hour_report as H

T0 = 1_800_000_000.0


def hour(d, pauses=(), minutes=60, slow_third=1.0, large_third=1.0, grow=0.0, limit=0, failed=0, waits=(), reads=(), silent=(), seconds_missing=0, says=()):
    """pauses: (second, length, who); waits: (second, ms everybody waited); reads: (end second, ms); silent: seconds in which the engine wrote nothing"""
    (d / "rec").mkdir(parents=True)
    n, quarter = minutes * 60, minutes * 15
    waits = dict(waits)
    with open(d / "mem.jsonl", "w") as f:
        for s in range(n - seconds_missing):
            f.write(json.dumps(dict(t=T0 + s + .5, anon=int(160000 + (max(0, s - 700) / n) * grow * 1024), file=70000, shmem=2000, kernel=1500, free=[2000, 1000], avail=75000, data=164000, rss_anon=160000, majfault=80, own_reclaim=0, at_limit=limit if s == 100 else 0,
                                    box_majfault=80, box_background=900, box_direct=0, box_stalls=0, compact=0, full_ms=waits.get(s, 0), some_ms=waits.get(s, 0))) + "\n")
    rows = []
    for q in range(4):
        for i, w in enumerate("abcd"):
            rows.append(dict(phase=f"open-{w}", who=w, at=T0 + q * quarter + 20 * i, turn=15.0, n=100, stood=[]))
        slower, larger = (1 / slow_third, large_third) if q == 2 else (1, 1)
        for i, w in enumerate("abcd"):   # turns as agents have them: so many tokens read, so many written, and a time for each
            r, t = random.Random(10 * (q % 2) + i), q * quarter + 90 + i
            while True:
                new, said = int(r.randrange(50, 900) * larger), int(r.randrange(40, 260) * larger)
                first, write = (.4 + new * .0015) * slower * r.uniform(.95, 1.05), said / 50 * slower * r.uniform(.95, 1.05)
                if t + first + write + 1 > (q + 1) * quarter:
                    break
                rows.append(dict(phase="four", who=w, at=T0 + t, sent=t, first=first, last=t + first + write, turn=first + write, new=new, n=said, stood=[]))
                t += first + write + .3
    for s, g, w in pauses:
        r = max((r for r in rows if r["who"] == w and r["at"] <= T0 + s), key=lambda r: r["at"])
        r["stood"].append([T0 + s, g])
    for r in rows[:failed]:
        r["error"] = "HTTP 500"
    (d / "hour.turns.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    quiet = {x for s in silent for x in range(int(s[0]), int(s[1]))}
    log = [(s + .9, f"batch acceptance: lane {k} source block offered 3 accepted 3 tokens 30") for s in range(n) if s not in quiet for k in range(4)]
    log += list(says)
    log += [(s, f"ds41 bulk: 900 rows at 140000 in 1 chunks, {ms} ms, 700 rows/s") for s, ms in reads]
    (d / "rec/log.jsonl").write_text("".join(json.dumps(dict(t=T0 + t, of="engine", l=x)) + "\n" for t, x in sorted(log)))


CASES = [
    ("a good hour", dict(), 0, "GOOD"),
    ("others were read", dict(pauses=[(605, 1.4, "b")], reads=[(607, 1500)], silent=[(605, 607)]), 0, "1 others' reads"),
    ("the box had no memory", dict(pauses=[(1005, 3.0, "a")], waits=[(1005, 900), (1006, 1000), (1007, 800)], silent=[(1005, 1009)]), 1, "1 pauses for want of memory"),
    ("the words were under way", dict(pauses=[(1205, 3.5, "c")]), 0, "1 on the way"),
    ("nobody knows", dict(pauses=[(1405, 3.5, "d")], silent=[(1405, 1409)]), 0, "1 not explained"),
    ("many short waits", dict(waits=[(s, 60) for s in range(1300, 1340)]), 1, "everybody waited for memory for 2.4 s in ten minutes"),
    ("at the container's limit", dict(limit=3), 1, "at the container's limit 3 times"),
    ("it grows", dict(grow=2.0), 1, "memory grew by"),
    ("it grows by its conversations", dict(grow=2.0, says=[(500, "conversation cache: parked 9000 tokens in 5 ms, parked=1 bytes=1073741824"), (3000, "conversation cache: parked 9000 tokens in 5 ms, parked=3 bytes=2684354560")]), 0, "of it the store of parked conversations +1.50 (it holds 2.5 GiB now)"),
    ("slower in the third quarter", dict(slow_third=.8), 1, "NOT GOOD: the third quarter -19% against the first, with equal turns"),
    ("larger turns in the third quarter", dict(large_third=1.5), 0, "GOOD"),   # (fewer of them, and each done as fast as ever)
    ("a request failed", dict(failed=1), 1, "1 requests failed"),
    ("a request's clock fired", dict(says=[(900, "[sfnx] engine process 7: the engine went on but said nothing of slot 2 for 301 s: that request ends, the others go on"), (901, "sfnx: slot 2 done: 88 tokens in 9000 ms (cancel), 3 slots decoding")]), 1, "a clock of the server fired 1 times"),
    ("stops are counted", dict(says=[(900 + s, "sfnx: slot 2 done: 88 tokens in 9000 ms (cancel), 3 slots decoding") for s in range(7)] + [(950, "[sfnx] done: 88 tokens in 9 s (9 tok/s) (disconnect, cancel=True)"), (949, "[batch-trace] 12.3 send> BSTOP 2")]), 0, "7 x stopped: the engine ended a reply before its end: 08:15:00"),
    ("the engine said nothing", dict(says=[(900, "[sfnx] engine process 7 said nothing for 600 s (2 slots): ended")]), 1, "1 x the engine's clock"),
    ("too short", dict(minutes=30), 3, "less than forty minutes"),
    ("the memory's record has a hole", dict(seconds_missing=900), 3, "NOT TO BE JUDGED"),
]


@pytest.mark.parametrize("title,how,want,words", CASES, ids=[c[0].replace(" ", "-") for c in CASES])
def test_hour(tmp_path, capsys, title, how, want, words):
    hour(tmp_path, **how)
    rc, said = H.main(tmp_path), capsys.readouterr().out
    assert rc == want and words in said, said


def test_missing(tmp_path, capsys):
    hour(tmp_path)
    (tmp_path / "mem.jsonl").unlink()
    assert H.main(tmp_path) == 3 and "MISSING: mem.jsonl" in capsys.readouterr().out
