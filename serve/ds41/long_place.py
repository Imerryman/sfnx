#!/usr/bin/env python3
"""Is it the length? The same 680 real words behind less of the same conversation, for texts whose words cost much behind all of it (long_place.sh; the finding: long_reads.sh, run 1225-120118-longreads).

long_place.py make FOLDER      writes FOLDER/place-*.bin from FOLDER's agent-a, agent-e, sources64 and sources75: BOS and the message that the words stand in alone (msg), or the last 16,000 and 32,000 words before them (t16, t32);
                               of the sources, which are one message, the last 6,000 (t6)
long_place.py judge FOLDER     what the words cost in FOLDER/place-*.lgr, beside the whole (WHOLE below), and the rule, written on 25 December 2026 at 12:29 UTC, before there was a figure:
  The text or the model, no fault of long reads: the message alone is at most 0.5 nats a word cheaper than the whole on at least one of the two agent texts.
  The long conversation harms: it is more than 0.5 cheaper on both. t16 and t32 say from which length on.
  A fault of the bulk read: the whole read in windows is more than 0.5 cheaper than read in bulk.
Exit code 0: the first; 3: one of the others; 1: files are missing for the rule."""
import struct, sys
from pathlib import Path

PLACE = 680
WHOLE = {"agent-a": 3.3583, "agent-e": 2.4596, "sources64": 1.2218, "sources75": 0.9033}   # `start` of that run: the same build, settings and placement


def words(path):   # fnx_run's .bin: "tokens", one dimension, float32
    b = path.read_bytes()
    n, = struct.unpack_from("<i", b)
    if b[4:4 + n] != b"tokens" or len(b) != 22 + 4 * struct.unpack_from("<q", b, 14)[0]: raise SystemExit(f"{path}: not a file of words")
    return [int(x) for x in struct.unpack_from(f"<{(len(b) - 22) // 4}f", b, 22)]


def write(path, ids): path.write_bytes(struct.pack("<i6siq", 6, b"tokens", 1, len(ids)) + struct.pack(f"<{len(ids)}f", *ids))


def make(folder):
    text = {t: words(folder / f"{t}.bin") for t in WHOLE}
    bos, user = text["sources75"][:2]
    out = {}
    for t in ("agent-a", "agent-e"):
        x = text[t]
        place = len(x) - PLACE
        last = max(i for i in range(place) if x[i] == user)
        if x[0] != bos: raise SystemExit(f"{t}: begins with another word than the sources")
        out[f"{t}-msg"], out[f"{t}-t16"], out[f"{t}-t32"] = [bos] + x[last:], [bos] + x[place - 16000:], [bos] + x[place - 32000:]
    for t in ("sources64", "sources75"): out[f"{t}-t6"] = [bos, user] + text[t][len(text[t]) - PLACE - 6000:]
    for name, ids in out.items():
        write(folder / f"place-{name}.bin", ids)
        assert words(folder / f"place-{name}.bin") == ids and ids[-PLACE:] == text[name.rsplit("-", 1)[0]][-PLACE:]
        print(f"place-{name}.bin: {len(ids) - PLACE} words, then the same {PLACE}")


def cost(path):   # nats a word, and how often the first choice is right; None: not there, or not whole
    if not path.exists(): return None
    b = path.read_bytes()
    k, n = struct.unpack_from("<Ii", b, 4)
    at = 12 + 4 * n
    if len(b) < at + 4: return None
    count, = struct.unpack_from("<i", b, at)
    row = struct.Struct("<if" + "if" * k)
    if len(b) != at + 4 + count * row.size: return None
    c, right = 0.0, 0
    for i in range(count):
        r = row.unpack_from(b, at + 4 + i * row.size)
        ids, v = r[2::2], r[3::2]
        c += r[1] - v[ids.index(r[0])] if r[0] in ids else r[1] - v[-1] + 1.0   # (as long_reads.py)
        right += r[0] == ids[0]
    return c / count, 100 * right / count


def judge(folder):
    ways = (("the message alone", "msg"), ("the last 6,000", "t6"), ("the last 16,000", "t16"), ("the last 32,000", "t32"), ("the last 16,000, in windows", "t16-windows"), ("the whole, in windows", "whole-windows"))
    got = {(t, w): cost(folder / f"place-{t}-{w}.lgr") for t in WHOLE for _, w in ways}
    print("What the same 680 words cost behind less of the same text, nats a word (and how many of them were the first choice)")
    print(f"{'':30s}" + "".join(f"{t:>18s}" for t in WHOLE))
    for name, w in ways: print(f"{name:30s}" + "".join(f"{'-' if not got[t, w] else f'{got[t, w][0]:.3f} ({got[t, w][1]:.0f}%)':>18s}" for t in WHOLE))
    print(f"{'the whole (12:01 UTC)':30s}" + "".join(f"{x:18.3f}" for x in WHOLE.values()))
    msg, win = [got[t, "msg"] for t in ("agent-a", "agent-e")], got["agent-a", "whole-windows"]
    print("The rule:")
    if not all(msg): print("  CANNOT BE JUDGED: a message alone is missing"); return 1
    less = [WHOLE[t] - m[0] for t, m in zip(("agent-a", "agent-e"), msg)]
    harm = all(x > 0.5 for x in less)
    print(f"  the message alone is {less[0]:+.3f} and {less[1]:+.3f} nats a word cheaper than the whole: " + ("THE LONG CONVERSATION HARMS" if harm else "the text or the model, no fault of long reads"))
    if win is None: print("  the whole in windows is missing: whether the bulk read has a part in it CANNOT BE JUDGED")
    else: print(f"  the whole in windows is {WHOLE['agent-a'] - win[0]:+.3f} cheaper than in bulk: " + ("A FAULT OF THE BULK READ" if WHOLE["agent-a"] - win[0] > 0.5 else "the bulk read has no part in it"))
    return 3 if harm or (win and WHOLE["agent-a"] - win[0] > 0.5) else 0 if win else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("make", "judge"): raise SystemExit(__doc__)
    sys.exit((make if sys.argv[1] == "make" else judge)(Path(sys.argv[2])))
