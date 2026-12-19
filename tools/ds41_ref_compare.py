"""Compare an autoregressive or teacher-forced ds41 .lgr against a Maya continuation.

Run through remote.sh (build kind; no model or GPU needed):
    python3 tools/ds41_ref_compare.py OUT.lgr ref/ds41_intervals_maya.bin
Teacher-forced top-1s prove the greedy prefix only up to the first mismatch.
"""
import argparse
import json
import math
import struct
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lgr", type=Path)
    ap.add_argument("expected", type=Path)
    a = ap.parse_args()
    raw = a.expected.read_bytes()
    if raw[:14] != struct.pack("<I6sI", 6, b"tokens", 1):
        raise ValueError("invalid prompt record")
    count = struct.unpack_from("<q", raw, 14)[0]
    values = struct.unpack_from(f"<{count}f", raw, 22)
    expected = [int(v) for v in values]
    if any(v != i for v, i in zip(values, expected)):
        raise ValueError("noninteger token")
    with a.lgr.open("rb") as f:
        if f.read(4) != b"LGR1":
            raise ValueError("invalid lgr magic")
        k, nprompt = struct.unpack("<Ii", f.read(8))
        prompt = struct.unpack(f"<{nprompt}i", f.read(4 * nprompt))
        steps, = struct.unpack("<i", f.read(4))
        prefix, first = 0, None
        for j in range(steps):
            taken, lse = struct.unpack("<if", f.read(8))
            pairs = [struct.unpack("<if", f.read(8)) for _ in range(k)]
            if not math.isfinite(lse) or any(not math.isfinite(v) for _, v in pairs):
                raise ValueError("nonfinite logits")
            if any(pairs[i][1] < pairs[i + 1][1] for i in range(k - 1)):
                raise ValueError("unsorted lgr logits")
            if j < len(expected) and first is None:
                if pairs[0][0] == expected[j]:
                    prefix += 1
                else:
                    first = {"position": j, "expected": expected[j], "greedy": pairs[0][0],
                             "top2_gap": pairs[0][1] - pairs[1][1],
                             "expected_gap": next((pairs[0][1] - v for i, v in pairs if i == expected[j]), None)}
        if f.read(1):
            raise ValueError("trailing lgr bytes")
    print(json.dumps({"lgr": str(a.lgr), "prompt_tokens": len(prompt), "steps": steps,
                      "expected_tokens": len(expected), "matched_greedy_prefix": prefix,
                      "first_difference": first}, indent=2))


if __name__ == "__main__":
    main()
