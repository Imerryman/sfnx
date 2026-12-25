import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafter_kept

TEXT = [10, 11, 12, 13, 14, 15, 16, 17, 18]   # the anchors at 100, 101, ..


def log(texts):
    return "".join(f"batch block: lane {lane} at {100 + i} of 2 anchor {w}: 1 0.5 2 0.5 3 0.5 4 0.5 {lane} 0.5\n" for i in range(len(TEXT)) for lane, t in enumerate(texts) for w in [t[i]])


def line(way, lane, words, chance=0.9):
    return f"{way} 0 {lane} 2 100 10 " + " ".join(f"{w} {chance}" for w in words) + "\n"


def table(words, text):
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as said:
        (Path(d) / "w").write_text(words), (Path(d) / "l").write_text(text)
        return drafter_kept.main(Path(d) / "w", Path(d) / "l"), said.getvalue()


class Kept(unittest.TestCase):
    # the parent's words are those of the log: the key by which a lane finds its text
    parent = line("parent", 0, [1, 2, 3, 4, 0]) + line("parent", 1, [1, 2, 3, 4, 1])

    def test_words_up_to_the_first_other_one(self):
        rc, said = table(self.parent + line("a", 0, [11, 12, 99, 14, 15]) + line("a", 1, [11, 12, 13, 14, 15]), log([TEXT, TEXT]))
        self.assertEqual(rc, 0, said)
        self.assertIn("2 lanes, the text behind 2 of them known", said)
        self.assertIn("3.500 a lane (0.500)", said)   # two and five; the parent's none, and one word is what it is held to
        self.assertIn("+2 -0", said)

    def test_the_cut_and_the_next_lane(self):
        self.assertEqual(drafter_kept.kept([11, 12, 13], [0.9, 0.6, 0.9], [11, 12, 13], 0.7), 1)
        self.assertEqual(drafter_kept.kept([11, 12, 13], [0.9, 0.6, 0.9], [11, 12, 13], 0.0), 3)

    def test_lanes_or_texts_that_are_missing(self):
        self.assertEqual(table(self.parent + line("a", 0, [11] * 5), log([TEXT, TEXT]))[0], 1)
        self.assertEqual(table(self.parent, "")[0], 1)
        gap = log([TEXT, TEXT]).replace("at 103 ", "at 999 ")   # a place is missing: no text goes over the gap
        self.assertIn("behind 0 of them", table(self.parent, gap)[1])


if __name__ == "__main__":
    unittest.main()
