"""Where a conversation's replies begin, as the lab's `turns=` run takes its reads: each ends right before one, so the tokens behind it are the model's own words (read_gate.py).

    python3 serve/ds41/reply_cuts.py IDS.bin FIRST [LAST [TOGETHER]]

IDS.bin: the conversation's tokens (turn_ids.py, tools/ids_prompt.py). Its replies are counted from 0. All that comes before reply FIRST is the first read; every other goes from the
end of a reply to the beginning of the TOGETHER-th after it (1), as far as LAST. Prints a line a read: how many tokens are held before it, and how many it reads to."""
import struct
import sys
from pathlib import Path

REPLY, END = 128804, 1   # <|Assistant|>, and what the engine stops at: the last token of a reply, which no lane holds before the next turn is read


def tokens(path):   # tools/ids_prompt.py's file: a name, one dimension, how many, as F32
    raw = Path(path).read_bytes()
    at = 4 + struct.unpack_from("<I", raw)[0] + 4
    n, = struct.unpack_from("<q", raw, at)
    return [int(x) for x in struct.unpack_from(f"<{n}f", raw, at + 8)]


def reply_cuts(ids, first, last=None, together=1):
    begins = [i for i, x in enumerate(ids) if x == REPLY]
    ends = [next((j for j in range(i, len(ids)) if ids[j] == END), len(ids)) for i in begins]
    begins = [i for i in begins if i + 2 < len(ids)]   # (a prompt's end is no reply: there is nothing to hold an answer to)
    last = len(begins) - 1 if last is None else min(last, len(begins) - 1)
    if not 0 <= first <= last or together < 1:
        raise SystemExit(f"reply_cuts: replies {first} to {last} of {len(begins)}")
    # (the last token of a prompt, behind REPLY, goes into the window that makes the first of the reply)
    return [(0, begins[first] + 1), *((ends[j - together], begins[j] + 1) for j in range(first + together, last + 1, together))]


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4, 5):
        raise SystemExit(__doc__)
    for held, read in reply_cuts(tokens(sys.argv[1]), *(int(x) for x in sys.argv[2:])):
        print(held, read)
