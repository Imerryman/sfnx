import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafter_split_times
from test_draft_times import run
from test_drafter_times import groups

SETS = (("h_story.bin", 1), ("h_lru.bin,/x/h_rust.bin", 2), ("h_lru.bin,/x/h_rust.bin,/x/h_review.bin,/x/h_plan.bin", 4))
CARD = "ds41 budget: card {0} VRAM (device {0}, node 1): weights 1393 + {1} resident experts 18504 + K/V pages 400 = 21028 MiB of usable 21449; room for 16 experts more, that move; free now 856 of {2} MiB\n"


def writes(ms):
    return "".join(groups(n, "40.00", ms[2]) if k == 4 else run(n, "40.00", "35.00", ms[k], 60, k) for n, k in SETS)


def arm(x):   # DRAFT_FAST and DRAFT_HEADS
    return f"lanes_decode set FNX_DS41_DRAFT_FAST={x[0]}\nlanes_decode set FNX_DS41_DRAFT_HEADS={x[1]}\n"


def table(off, r21, both, residents=3911, used=(31000, 15900), order=("20", "24", "34", "34", "24", "20")):
    with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()) as said:
        for side, text, n in (("off", "".join(arm(x) + writes(off) for x in ("20", "32", "32", "20")), 3911), ("on", "".join(arm(x) + writes(both if x[1] == "4" else r21) for x in order), residents)):
            d = Path(t) / side
            d.mkdir()
            (d / "split.log").write_text(text)
            (d / "split.err").write_text("".join(CARD.format(c, n if c > 3 else 4320, 32494 if c % 4 < 2 else 16144) for c in range(8)))
            (d / "gpu.csv").write_text("t,idx,temp,power,util,mem,sm_mhz\n" + "".join(f"5,{c},50,100.0,90,{used[c % 4 > 1]},1530\n" for c in range(8)))
        return drafter_split_times.main(Path(t) / "off", Path(t) / "on"), said.getvalue()


class Limits(unittest.TestCase):
    def test_the_cards_limits(self):
        rc, said = table({1: "2.90", 2: "4.20"}, {1: "2.50", 2: "3.50"}, {1: "2.00", 2: "3.15"}, 3906)
        self.assertEqual(rc, 0, said)
        for line in ("limit R21: a draft for two streams -0.70 ms, limit -0.60: yes", "limit R21: a draft for one stream -0.40 ms, limit -0.30: yes", "limit R20 on R21: a draft for two streams -0.35 ms, limit -0.40: NO",
                     "3906 resident experts, -5, limit -20: yes", "244 MiB free at the least on any card, limit 128: yes"):
            self.assertIn(line, said)

    def test_too_few_experts_and_no_room(self):
        said = table({1: "2.90", 2: "4.20"}, {1: "2.50", 2: "3.50"}, {1: "2.00", 2: "3.00"}, 3880, (32400, 15900))[1]
        self.assertIn("3880 resident experts, -31, limit -20: NO", said)
        self.assertIn("94 MiB free at the least on any card, limit 128: NO", said)

    def test_a_run_is_missing(self):
        ms = {1: "2.90", 2: "4.20"}
        self.assertEqual(table(ms, ms, ms, order=("20", "24", "34", "34", "24"))[0], 1)


if __name__ == "__main__":
    unittest.main()
