"""The judge of serve/ds41/order.py: what it says of times that are made up here."""
import os
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import order


def rows(gain=.5, dearer=1.05, beside=.5, sooner=.65, later=1.08, longs=8, pairs=6, turns=9, seed=1):
    """Two sides: without the setting first words of 1 to 6 s, with it `gain` of that (`beside`: with two long reads at once); a long read of 1.2 ms a token, with it `dearer` times that; two at once are
    through after 30 and 33 s, with it `sooner` and `later` times that."""
    rng, out = random.Random(seed), []
    for arm in (0, 1):
        for k in range(longs):
            out += [dict(arm=arm, long=k, first=rng.uniform(1, 6) * (gain if arm else 1)) for _ in range(turns)]
            out.append(dict(arm=arm, long=k, which=0, whole=24_000 * 1.2e-3 * (dearer if arm else 1) * rng.uniform(.99, 1.01), read=24_000))
        for k in range(pairs):
            out += [dict(arm=arm, pair=k, first=rng.uniform(1, 6) * (beside if arm else 1)) for _ in range(turns)]
            out += [dict(arm=arm, pair=k, which=w, whole=s * (f if arm else 1) * rng.uniform(.99, 1.01), read=24_000) for w, s, f in ((0, 30, sooner), (1, 33, later))]
    return out


class Judge(unittest.TestCase):
    def test_what_the_rule_wants(self):
        lines, wrong = order.judge(rows())
        self.assertEqual((len(lines), wrong), (7, []))
        for n, says in ((0, r"^beside one: first word, 19 in 20 within: 5\.\d\d s -> [23]\.\d\d s, -[45]\d% \(95 in 100: -\d\d to -\d\d; at most -10\); 72 and 72 of them$"), (1, r"\(95 in 100: -\d\d to -\d\d\); 72"),
                        (2, r"^beside one: the long read, ms a token: 1\.\d\d -> 1\.2\d, \+\d% .* at most \+15\); 8 and 8 of them$"), (3, r"^beside two: first word, 19 in 20 within: 5\..* 54 and 54 of them$"),
                        (5, r"^beside two: the first long read's first word: (29|30)\.\d\d s -> 19\.\d\d s, -3\d% .* at most -15\); 6 and 6 of them$"),
                        (6, r"^beside two: the second one's: 3\d\.\d\d s -> 3\d\.\d\d s, \+\d% .* at most \+15\); 6 and 6 of them$")):
            self.assertRegex(lines[n], says)

    def test_what_breaks_it(self):
        for what, r in (("beside one: first word, 19 in 20 within: -", rows(gain=.97)), ("beside one: first word, 19 in 20 within: +", rows(gain=1.3)), ("a token: +", rows(dearer=1.3)),
                        ("beside two: first word, 19 in 20 within: ", rows(beside=.97)), ("the first long read's first word: -", rows(sooner=.9)), ("the second one's: +", rows(later=1.2)),
                        ("the server went", rows() + [dict(what="a short turn", arm=1, error="the server went")]),
                        ("only 0 rounds of the kind 'long'", [x for x in rows() if x["arm"] == 0]), ("only 1 rounds of the kind 'long'", [x for x in rows() if x.get("long", 0) == 0]),
                        ("only 0 rounds of the kind 'pair'", [x for x in rows() if not ("pair" in x and x.get("which") == 1)])):
            with self.subTest(what=what):
                wrong = order.judge(r)[1]
                self.assertEqual([what in w for w in wrong].count(True), 1, wrong)
                self.assertLessEqual(len(wrong), 2 if "only" in what else 1, wrong)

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
        self.assertGreater(len(code.code), 3.3 * (order.LONG * (8 + 2 * 6) + 3 * 1500 + 100 * 600))
        seen = 0
        for n in (1500, 24_000, 100, 24_000, 100):
            self.assertEqual(code.code.index(code.piece(n), seen), seen)
            seen += int(n * 3.3)


if __name__ == "__main__":
    unittest.main()
