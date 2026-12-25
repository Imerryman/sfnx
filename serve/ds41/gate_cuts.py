"""gate_cuts.py IDS.bin CUTS STARTS: the reads of gate_reads.sh out of a recorded conversation, a line `held read` each. CUTS: a list of that conversation whose first line ends where the replies of its own run begin.

From STARTS places, each the end of a reply, one behind the other, five reads each: they end where a reply of the model's own of 32 tokens or more begins, the first behind 400 to 749 rows, then behind 750 to 1,024,
1,025 to 1,899, 1,900 to 2,999 and 3,000 to 4,090. A place from which one of the five is missing is passed over."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parent)]
from reply_cuts import END, REPLY, tokens

SIZES, BEHIND = ((400, 749), (750, 1024), (1025, 1899), (1900, 2999), (3000, 4090)), 32


def choose(ids, first, starts):
    begins = [i for i, x in enumerate(ids) if x == REPLY and i + BEHIND + 8 < len(ids)]
    ends = [next((j for j in range(i, len(ids)) if ids[j] == END), None) for i in begins]
    cuts, at = [(0, first)], begins.index(first - 1)
    while at < len(begins) and ends[at] is not None and len(cuts) < 1 + starts * len(SIZES):
        held, five = ends[at], []
        for least, most in SIZES:
            five.append(next((j for j in range(at + 1, len(begins)) if least <= begins[j] + 1 - held <= most and (ends[j] or len(ids)) - begins[j] >= BEHIND + 2), None))
        if None in five:
            at += 1
            continue
        cuts += [(held, begins[j] + 1) for j in five]
        at = five[-1]   # (it goes on behind the reply that the longest one ends at)
    return cuts


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    first = int(Path(sys.argv[2]).read_text().split()[1])
    for held, read in choose(tokens(sys.argv[1]), first, int(sys.argv[3])):
        print(held, read)
