import contextlib, io, tempfile, unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_times


def run(name, ms, check, draft, windows=54, lanes=1):
    return (f"lanes_decode /bench/held/{name} ({lanes} lanes): prompts read in 0.2 s; every lane in: 107.7 tok/s, 3.89 rows and {ms} ms a window ({windows} windows); overall 192 tokens, 107.7 tok/s, {windows} windows, "
            f"{ms} ms a window (verify {check}), 3.56 tokens a lane a window, drafts 138 of 156\n"
            f"lanes_decode /bench/held/{name} ({lanes} lanes): every lane in, a window: verify {check} ms, drafting {draft} ms (0.98 draft-layer calls), the rest 0.04 ms; graph captures in 0 of 54 windows, 0.00 ms each\n")


def table(text, *more):
    with tempfile.NamedTemporaryFile("w", suffix=".log") as f, contextlib.redirect_stdout(io.StringIO()) as said:
        f.write(text), f.flush()
        return draft_times.main(f.name, *more), said.getvalue()


SET = "lanes_decode set FNX_DS41_DRAFT_CARDS={}\n"


class Times(unittest.TestCase):
    def test_off_on_on_off(self):
        rc, said = table(SET.format(0) + run("h_story.bin", "30.00", "26.00", "4.00") + SET.format(1) + run("h_story.bin", "29.70", "25.60", "4.10") + run("h_story.bin", "29.80", "25.70", "4.10") + SET.format(0) + run("h_story.bin", "30.10", "26.10", "4.00"))
        self.assertEqual(rc, 0)
        self.assertIn("story: with it a window -0.30 ms (check -0.40, draft +0.10); two runs of an arm lie up to 0.10 apart\n", said)

    def test_other_windows_are_told(self):
        rc, said = table(run("h_lru.bin,/bench/held/h_rust.bin", "40.00", "35.00", "5.00", 60, 2) + SET.format(1) + run("h_lru.bin,/bench/held/h_rust.bin", "39.00", "34.00", "5.00", 62, 2))
        self.assertEqual(rc, 0)
        self.assertIn("lru,rust: with it a window -1.00 ms", said), self.assertIn("not the same number of windows", said)

    def test_a_draft_that_has_to_be_shorter(self):
        name, on, off = "h_lru.bin,/bench/held/h_rust.bin", "lanes_decode set FNX_DS41_DRAFT_CARDS=1\n", "lanes_decode set FNX_DS41_DRAFT_CARDS=0\n"
        for draft, rc in (("4.05", 0), ("4.20", 1)):
            got, said = table(off + run(name, "40.00", "35.00", "4.80", 60, 2) + on + run(name, "39.00", "35.00", draft, 60, 2), "FNX_DS41_DRAFT_CARDS", "2:-0.7")
            self.assertEqual(got, rc, said), self.assertIn("yes" if rc == 0 else "NO", said)
        self.assertEqual(table(off + run("h_story.bin", "40", "35", "4.80") + on + run("h_story.bin", "39", "35", "3.00"), "FNX_DS41_DRAFT_CARDS", "2:-0.7")[0], 1)   # (nothing with two streams)

    def test_a_run_without_its_partner(self):
        rc, said = table(SET.format(1) + run("h_story.bin", "30.00", "26.00", "4.00"))
        self.assertEqual(rc, 1), self.assertIn("story: no partner", said)
        self.assertEqual(table("")[0], 1)


if __name__ == "__main__": unittest.main()
