"""kept_drafts.py on a made-up run: what is offered, what is kept, and its verdict. No card, no model."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kept_drafts import kept, main


class KeptDrafts(unittest.TestCase):
    def test_offered_and_kept(self):
        draft = [(7, .9), (8, .8), (9, .95), (1, .6), (2, .99)]
        self.assertEqual(kept(draft, [7, 8, 9, 1, 2], .7, 5), (3, 3))     # not past the first that is not sure
        self.assertEqual(kept(draft, [7, 5, 9, 1, 2], .7, 5), (3, 1))
        self.assertEqual(kept(draft, [7, 8, 9, 1, 2], .7, 2), (2, 2))
        self.assertEqual(kept(draft, [7], .7, 5), (1, 1))                 # the text's end
        self.assertEqual(kept(draft, [7, 8], .95, 5), (0, 0))

    def run_with(self, wrong, prompts=12, lanes=3):
        """`wrong(prompt, k)`: the split draft misses there"""
        shadow, log, p = [], [], 0
        for _ in range(prompts // lanes):
            shadow.append("# an Engine")
            texts = [[(p + i) * 1000 + k for k in range(60)] for i in range(lanes)]
            for k in range(0, 50, 5):
                for i in range(lanes):
                    right = [(texts[i][k + 1 + j], .9) for j in range(5)]
                    split = [(-1, .9), *right[1:]] if wrong(p + i, k) else right
                    shadow.append(" ".join(map(str, (i, 300 + k, texts[i][k], *(x for d in right + split for x in d)))))
            log += [f"lanes_decode ids lane={i}:" + "".join(f" {t}" for t in texts[i]) for i in range(lanes)]
            p += lanes
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as said:
            (Path(d) / "s").write_text("\n".join(shadow)), (Path(d) / "l").write_text("\n".join(log))
            good = main(Path(d) / "s", Path(d) / "l")
        return good, said.getvalue()

    def test_verdict(self):
        good, said = self.run_with(lambda p, k: False)
        self.assertTrue(good and "+0.00 +- 0.00 points" in said and "same five tokens in 100.0%" in said, said)
        good, said = self.run_with(lambda p, k: p == 3 and k == 10)   # one of 120 requests: 0.8 points
        self.assertTrue(good and "-0.83" in said, said)
        good, said = self.run_with(lambda p, k: k == 10)               # one in ten
        self.assertFalse(good, said)
        self.assertFalse(self.run_with(lambda p, k: False, prompts=9)[0])

    def test_another_text(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "s").write_text("# an Engine\n0 300 5 " + "1 .9 " * 10), (Path(d) / "l").write_text("lanes_decode ids lane=0: 6 7 8")
            with self.assertRaises(SystemExit):
                main(Path(d) / "s", Path(d) / "l")


if __name__ == "__main__":
    unittest.main()
