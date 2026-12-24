"""The judge of serve/ds41/order.py: what it says of times that are made up here."""
import os
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import order


def rows(gain=.5, dearer=1.05, longs=8, turns=9, seed=1):
    """Two sides: without the setting first words of 1 to 6 s, with it `gain` of that; a long read of 1.2 ms a token, with it `dearer` times that."""
    rng, out = random.Random(seed), []
    for arm in (0, 1):
        for k in range(longs):
            out += [dict(arm=arm, long=k, first=rng.uniform(1, 6) * (gain if arm else 1)) for _ in range(turns)]
            out.append(dict(arm=arm, long=k, whole=24_000 * 1.2e-3 * (dearer if arm else 1) * rng.uniform(.99, 1.01), read=24_000))
    return out


class Judge(unittest.TestCase):
    def test_what_the_rule_wants(self):
        lines, wrong = order.judge(rows())
        self.assertEqual((len(lines), wrong), (3, []))
        self.assertRegex(lines[0], r"^first word, 19 in 20 within: 5\.\d\d s -> 2\.\d\d s, -5\d% \(95 in 100: -\d\d to -\d\d\); 72 and 72 of them$")
        self.assertRegex(lines[2], r"^a long read, ms a token: 1\.\d\d -> 1\.2\d, \+\d% ")

    def test_what_breaks_it(self):
        for what, r in (("sooner", rows(gain=.97)), ("sooner", rows(gain=1.3)), ("more time a token", rows(dearer=1.3)), ("the server went", rows() + [dict(what="a short turn", arm=1, error="the server went")]),
                        ("only 0 long reads", [x for x in rows() if x["arm"] == 0]), ("only 1 long reads", [x for x in rows() if x["long"] == 0])):
            with self.subTest(what=what):
                wrong = order.judge(r)[1]
                self.assertTrue(any(what in w for w in wrong), wrong)

    def test_the_ranges_cover_what_is_true(self):
        """... in about 95 of 100 runs: of the mean, whose true change is known here"""
        hits = 0
        for seed in range(60):
            line = order.judge(rows(seed=seed), draws=400)[0][1]
            low, high = (int(x) for x in line.split("95 in 100: ")[1].split(")")[0].split(" to "))
            hits += low <= -50 <= high
        self.assertGreaterEqual(hits, 48, "of 60")


class Texts(unittest.TestCase):
    def test_no_piece_twice(self):
        """One server's prompts together are shorter than the tree's code, and no two of them share a piece."""
        os.chdir(Path(__file__).parents[2])
        code = order.Code()
        self.assertGreater(len(code.code), 3.3 * (order.LONG * 8 + 3 * 1500 + 100 * 200))
        seen = 0
        for n in (1500, 24_000, 100, 24_000, 100):
            self.assertEqual(code.code.index(code.piece(n), seen), seen)
            seen += int(n * 3.3)


if __name__ == "__main__":
    unittest.main()
