"""read_gate.py's verdict on tables made up for it: what passes, and each rule by itself. No card, no model."""
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_gate import report

ARMS = ("FNX_DS41_BULK_COPY=2", "-", "moved", "FNX_DS41_BULK_X=1")


class ReadGate(unittest.TestCase):
    def verdict(self, change, rows=190, reads=30, arms=ARMS):
        """`change(turn, j, line)` makes the change's (cost, KL from the yardstick, KL from arm 1) of what would be right, and arm 2's KL from arm 1."""
        rng, said = random.Random(5), []
        lines = ["# made up", *(f"# arm {i} {name}" for i, name in enumerate(arms))]
        for turn in range(1, reads + 1):
            for j in range(32):
                cost = rng.random()
                now = cost + rng.gauss(0, .02)
                fair = [now + (.01 if j % 2 else -.01), 1e-3 * rng.random(), 1e-3 * rng.random()]
                moved = 1e-3 * rng.random()
                mine, moved = change(turn, j, fair, moved)
                for i, (c, first, second) in enumerate(((cost, 0, 1e-3), (now, 1e-3 * rng.random(), 0), (cost, 1e-3, moved), mine)[:len(arms)]):
                    lines.append(f"{turn} {rows} 1000 {j} {i} 0 {c:.6f} {first:.4e} {second:.4e} 7 1.0")
        with tempfile.TemporaryDirectory() as d:
            (path := Path(d) / "t").write_text("\n".join(lines) + "\n")
            good = report([path], said.append)
        return good, "\n".join(said)

    def test_a_change_as_good_as_the_engine_with_experts_elsewhere(self):
        good, said = self.verdict(lambda t, j, fair, moved: (fair, moved))
        self.assertTrue(good, said)
        self.assertIn("PASSES", said)

    def test_the_same_bits(self):
        good, said = self.verdict(lambda t, j, fair, moved: ((fair[0], fair[1], 0), moved))
        self.assertTrue(good and "arm 1's bits" in said, said)

    def test_tokens_that_cost_more(self):
        good, said = self.verdict(lambda t, j, fair, moved: ((fair[0] + .02, *fair[1:]), moved))
        self.assertFalse(good)
        self.assertIn("nat more", said)

    def test_farther_from_the_yardstick(self):
        good, said = self.verdict(lambda t, j, fair, moved: ((fair[0], fair[1] * 1.5, fair[2]), moved))
        self.assertFalse(good)
        self.assertIn("as far from the yardstick", said)

    def test_too_many_places_that_differ(self):
        # 4 of 960 positions over 0.1 are more than 3 in 1,000 when arm 2 has none; when it has two they are not
        four = lambda t, j, fair, moved: ((*fair[:2], .2 if j == 3 and t <= 4 else fair[2]), .2 if j == 5 and t <= 2 and self.two else moved)
        self.two = False
        self.assertFalse(self.verdict(four)[0])
        self.two = True
        self.assertTrue(self.verdict(four)[0])

    def test_one_place_that_differs_a_lot(self):
        # what the KL of 0.70 of 12-23 was: fine where arm 2 leaves arm 1, too, and named where it does not
        one = lambda t, j, fair, moved: ((*fair[:2], .7 if (t, j) == (9, 0) else fair[2]), self.there if (t, j) == (9, 0) else moved)
        self.there = .4
        self.assertTrue(self.verdict(one)[0])
        self.there = 1e-3
        good, said = self.verdict(one, rows=2300, reads=22)
        self.assertFalse(good)
        self.assertIn("KL 0.70 at read 9 of file 1, token 0, 2300 rows", said)
        self.assertIn("longer reads: 22, 704 tokens", said)

    def test_arms_that_are_not_the_gates(self):
        for arms in (ARMS[:3], (*ARMS[:2], "FNX_DS41_BULK_X=2", ARMS[3])):
            with self.assertRaises(SystemExit):
                self.verdict(lambda t, j, fair, moved: (fair, moved), arms=arms)


if __name__ == "__main__":
    unittest.main()
