import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafter_times
from test_draft_times import run

SETS = (("h_lru.bin,/x/h_rust.bin", 2), ("h_lru.bin,/x/h_rust.bin,/x/h_review.bin", 3), ("h_lru.bin,/x/h_rust.bin,/x/h_review.bin,/x/h_plan.bin", 4))


def groups(name, cycle, draft):   # the lab's own words of 24 December, with these figures
    return (f"lanes_decode /bench/held/{name} (4 lanes, 2 groups interleaved): prompts read in 0.4 s; every lane in: 235.0 tok/s (383 tokens in 1630 ms); overall 768 tokens in {float(cycle) * 50:.0f} ms, 233.8 tok/s, "
            f"100 windows, 3.79 rows a window, 10.32 ms a window waiting for results, {draft} ms a window drafting/planning, 4.278 cycle ms per token, drafts 270 of 318\n"
            f"lanes_decode /bench/held/{name} (4 lanes, 2 groups): 0 graphs captured, 0 ms of 1643\n")

SET = {a: "".join(f"lanes_decode set FNX_DS41_DRAFT_{k}={v}\n" for k, v in {"RECORD": "", "FAST": 2, "PLANES": 0, "HEADS": 0, **more}.items())
       for a, more in dict(record={"RECORD": "/out/drafts.bin"}, off={}, R14={"FAST": 3}, R07={"PLANES": 3}, R22={"HEADS": 2}).items()}


def table(draft, ms, order=("record", "off", "R14", "R07", "R22", "R22", "R07", "R14", "off")):
    text = "".join(SET[a] + "".join(groups(n, ms.get(a, "40.00"), draft.get(a, "4.00")) if k == 4 else run(n, "40.00", "35.00", draft.get(a, "4.00"), 60, k) for n, k in SETS) for a in order)
    with tempfile.NamedTemporaryFile("w", suffix=".log") as f, contextlib.redirect_stdout(io.StringIO()) as said:
        f.write(text), f.flush()
        return drafter_times.main(f.name), said.getvalue()


class Limits(unittest.TestCase):
    def test_each_card_by_its_own(self):
        rc, said = table({"R14": "3.87", "R07": "3.90", "R22": "3.80"}, {"R07": "39.80", "R22": "39.94"})
        self.assertEqual(rc, 0, said)
        for line in ("limit R14: a draft for 2 streams -0.130 ms, limit -0.12: yes", "limit R07: a draft for 2 streams -0.100 ms, limit -0.12: NO", "limit R07: a pair's cycle among 4 writers -0.200 ms, limit -0.12: yes",
                     "limit R07: a draft for 3 streams -2.5%, limit +1%: yes", "limit R22: a draft for 2 streams -0.200 ms, limit -0.18: yes", "limit R22: a pair's cycle among 4 writers -0.060 ms, limit -0.12: NO"):
            self.assertIn(line, said)

    def test_a_run_is_missing(self):
        self.assertEqual(table({}, {}, ("off", "R14", "R07", "R22", "R22", "R07", "R14"))[0], 1)
        self.assertEqual(table({}, {}, ())[0], 1)


if __name__ == "__main__":
    unittest.main()
