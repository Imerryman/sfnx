"""judge.py's distance between two files of scores, and its limit: what a closing run (window.sh, ROUNDED=1) is let through by. No model: files with probabilities made up here."""
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

JUDGE = Path(__file__).resolve().parent / "judge.py"


def scores(path, places):
    """fnx_run's file: for each place its 64 best (token, probability) of a whole vocabulary, whatever they add up to"""
    data = b"LGR1" + struct.pack("<Iiii", 64, 1, 7, len(places))
    for best in places:
        assert len(best) == 64
        data += struct.pack("<if", 5, 2.0) + b"".join(struct.pack("<if", token, 2.0 + math.log(p)) for token, p in best)
    Path(path).write_bytes(data)


def flat(mass, first=0): return [(first + i, mass / 64) for i in range(64)]


class Judge(unittest.TestCase):
    def judged(self, a, b, limit="0.0003,0.995"):
        with tempfile.TemporaryDirectory() as d:
            scores(f"{d}/a.lgr", a), scores(f"{d}/b.lgr", b)
            done = subprocess.run([sys.executable, str(JUDGE), "--limit", limit, "-", f"{d}/a.lgr", f"{d}/b.lgr"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertRegex(done.stdout, "KL mean", done.stdout)
        return done.returncode, float(done.stdout.split("KL mean ")[1].split()[0]), done.stdout

    def test_the_same(self):
        self.assertEqual(self.judged([flat(.9)] * 10, [flat(.9)] * 10)[:2], (0, 0.0))

    def test_what_lies_outside_the_64_counts(self):
        # the same 64 tokens with 0.064 of the whole and with 0.128: over these alone it would be -0.044
        code, kl, _ = self.judged([flat(.064)] * 10, [flat(.128)] * 10)
        self.assertEqual(code, 1)
        self.assertAlmostEqual(kl, .064 * math.log(.5) + .936 * math.log(.936 / .872), delta=2e-3)
        self.assertGreater(kl, .02)

    def test_a_little_noise_and_too_much(self):
        def noisy(by): return [[(i, .9 / 64 * math.exp(by * (-1) ** i)) for i in range(64)]] * 10
        self.assertEqual(self.judged([flat(.9)] * 10, noisy(.01))[0], 0)
        self.assertEqual(self.judged([flat(.9)] * 10, noisy(.1))[0], 1)

    def test_other_tokens(self):   # half of the 64 are others: they are the other tokens' share on either side, and a KL below zero is never the result
        code, kl, _ = self.judged([flat(.9)] * 10, [flat(.9, first=32)] * 10)
        self.assertGreaterEqual(kl, 0)
        self.assertEqual(code, 1)   # (its first choice is another one)

    def test_the_same_best_token_and_63_others(self):   # what the two have in common is the same to the last bit, and so is the rest as a whole
        a, b = [(0, .2)] + [(i, .01) for i in range(1, 64)], [(0, .2)] + [(i + 100, .005) for i in range(1, 64)]
        code, kl, said = self.judged([a] * 10, [b] * 10)
        self.assertLess(abs(kl), 1e-6)
        self.assertRegex(said, "first choice agrees 10 of 10, the other tokens' share differs by [0-9.e+-]+, 6.3e-01 stand")
        self.assertEqual(code, 1, said)

    def test_a_swap_at_the_64th_place(self):   # what noise does: one token of 64 gives its place to another that has as much
        a = [(0, .9)] + [(i, 1e-6) for i in range(1, 64)]
        self.assertEqual(self.judged([a] * 10, [a[:63] + [(99, 1e-6)]] * 10)[0], 0)

    def test_the_share_outside_alone(self):   # the best token as it was, and twice as much for what is outside: a KL that a lower bound hardly shows
        a = [[(0, .99)] + [(i, 1e-6) for i in range(1, 64)]] * 10
        b = [[(0, .985)] + [(i, 1e-6) for i in range(1, 64)]] * 10
        code, kl, said = self.judged(a, b, "0.002,0.995")
        self.assertLess(kl, .002)
        self.assertEqual(code, 1, said)

    def test_first_choices(self):
        def places(other): return [flat(.9) if i >= other else [(63, .9 / 64)] + flat(.9)[:63] for i in range(1000)]
        self.assertEqual(self.judged(places(0), places(5), "1,0.995")[0], 0)
        self.assertEqual(self.judged(places(0), places(6), "1,0.995")[0], 1)


if __name__ == "__main__":
    unittest.main()
