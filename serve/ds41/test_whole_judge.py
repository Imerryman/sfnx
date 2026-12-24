"""whole_cuts.py and whole_judge.py on made-up conversations and tables: python3 serve/ds41/test_whole_judge.py, in a tree that has read_gate.py and reply_cuts.py."""
import contextlib
import io
import random
import struct
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parent), "serve/ds41"]
import reply_cuts as R
import whole_cuts as C
import whole_judge as J


def conversation(replies, before):   # (each: a user's 300 tokens, the mark, the reply's, its end)
    ids = [7] * before
    for n in replies:
        ids += [7] * 300 + [R.REPLY] + [9] * n + [R.END]
    return ids + [7] * 50


def ids_file(path, ids): path.write_bytes(struct.pack("<I", 3) + b"ids" + struct.pack("<Iq", 1, len(ids)) + struct.pack(f"<{len(ids)}f", *ids))


def tables(out, name, own, answer, broken=None):   # answer(way, read, token) -> (cost, first choice)
    (out / f"{name}.own").write_text("".join(f"{n}\n" for n in own))
    for way in J.WAYS:
        lines = ["# made up", "# arm 0 -", "# reads " + " ".join("128" for _ in own)]
        for turn in range(1, len(own) + 1):
            for j in range(128):
                c, top = answer(way, turn, j) if j < own[turn - 1] else (50.0 if way == "fp16" else 0.0, 1 if way == "fp16" else 2)   # behind a reply's end: not to count
                lines.append(f"{turn} 400 1000 {j} 0 0 {c:.6f} 0.5 {top} 1.0 0")
        lines.append("# end")
        if broken == (name, way): lines = lines[:-30]
        (out / f"{name}_{way}.txt").write_text("\n".join(lines) + "\n")


def judged(answer, broken=None, drop=None):
    with tempfile.TemporaryDirectory() as d:
        out, own = Path(d), [5, 128, 40, 90, 128, 17, 128, 64] * 7
        for name in "ce": tables(out, name, own, answer, broken)
        if drop: (out / drop).unlink()
        said = io.StringIO()
        with contextlib.redirect_stdout(said): rc = J.main(out, ["c", "e"])
        return int(rc), said.getvalue()


def noise(way, turn, j, size=0.02):   # another rounding: every way its own, none better
    r = random.Random(f"{way} {turn} {j}")
    return 0.3 + r.gauss(0, size), 1 if r.random() > 0.006 else 2


def shifted(by, reads=None): return lambda way, turn, j: (noise(way, turn, j)[0] + (by if way == "fp16" and (reads is None or turn in reads) else 0), noise(way, turn, j)[1])


def flips(way, share):
    def answer(w, turn, j):
        c, top = noise(w, turn, j)
        return c, 3 if w == way and random.Random(f"flip {turn} {j}").random() < share else top
    return answer


CASES = [
    ("three roundings, none better", dict(answer=noise), 0, "CLEARED"),
    ("fp16 costs 0.004 nat more, everywhere", dict(answer=shifted(0.004)), 1, "nat more than with fp32"),
    ("fp16 costs 0.02 more, behind one read of 56", dict(answer=shifted(0.02, {3})), 0, "CLEARED"),
    ("fp16 costs less", dict(answer=shifted(-0.01)), 0, "CLEARED"),
    ("fp16 costs 0.3 more with much scatter", dict(answer=lambda w, t, j: (noise(w, t, j, 3.0)[0] + (0.3 if w == "fp16" else 0), 1 if w != "fp32" else 1 + (j == 0))), 1, "standard errors"),
    ("fp32's first choice is another at 2 in 100", dict(answer=flips("fp32", 0.02)), 1, "another first choice than fp32"),
    ("the chunks' first choice is another at 2 in 100", dict(answer=flips("chunks", 0.02)), 0, "CLEARED"),
    ("fp16's is another at 2 in 100: both others say so", dict(answer=flips("fp16", 0.02)), 0, "CLEARED"),
    ("a table cut short", dict(answer=noise, broken=("e", "fp32")), 3, "VOID"),
    ("a table missing", dict(answer=noise, drop="c_chunks.txt"), 3, "no table for chunks"),
    ("fp32 did nothing", dict(answer=lambda w, t, j: noise("fp16" if w == "fp32" else w, t, j)), 3, "the setting did nothing"),
]
bad = 0
for title, how, want, words in CASES:
    rc, said = judged(**how)
    ok = rc == want and words in said
    bad += not ok
    print("ok " if ok else "BAD", f"{title}: {rc}", "" if ok else f"(wanted {want} and '{words}')\n{said}")

ids = conversation([20, 1, 30, 40, 50, 60, 70, 80, 90, 100, 110], 1000)
got = C.cuts(ids, 1600, 4)
ends = [i for i, x in enumerate(ids) if x == R.END]
checks = {
    "the first read ends behind a reply's mark": ids[got[0][1] - 1] == R.REPLY and got[0][0] == 0 and got[0][1] > 1600,
    "every read begins at a reply's end and ends behind a mark": all(ids[a] == R.END and ids[b - 1] == R.REPLY for a, b, _ in got[1:]),
    "reads follow each other": all(x[1] < y[0] for x, y in zip(got, got[1:])),
    "a long one, then a turn alone": all((b - a > 700) == (k % 2 == 0) for k, (a, b, _) in enumerate(got[1:])),
    "own: the reply's tokens and its end": all(ids[b + n] == R.END and R.END not in ids[b:b + n] for _, b, n in got[1:]),
}
with tempfile.TemporaryDirectory() as d:
    ids_file(Path(d) / "x.bin", ids)
    checks["the file reads back"] = R.tokens(Path(d) / "x.bin") == ids
log = "lanes_decode set FNX_TURNS_TABLE=/out/c_fp16.txt\nturns /x/c.bin: 121431 tokens read in 45.0 s\nturns 1: 420 rows at 121500, ms: 600\nturns 2: 5000 rows at 122000, ms: 2500\nlanes_decode set FNX_DS41_BULK_SUM32=1\n" \
      "lanes_decode set FNX_TURNS_TABLE=/out/c_fp32.txt\nturns /x/c.bin: 121431 tokens read in 49.5 s\nturns 1: 420 rows at 121500, ms: 618\nturns 2: 5000 rows at 122000, ms: 2700\n"
said = io.StringIO()
with contextlib.redirect_stdout(said): J.prices(J.times(log), ["c", "e"])
checks["prices"] = "+10.0%" in said.getvalue() and "(1): 600 ms as fp16, +3.0% as fp32" in said.getvalue() and "+8.0% as fp32" in said.getvalue()
for title, ok in checks.items():
    bad += not ok
    print("ok " if ok else "BAD", title, "" if ok else f"{got} {said.getvalue()}")
raise SystemExit(bool(bad))
