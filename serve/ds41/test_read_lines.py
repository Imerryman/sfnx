"""read_lines.py on made-up engine logs: python3 -m unittest test_read_lines (in serve/ds41)."""
import contextlib, io, random, tempfile, unittest
from pathlib import Path

import read_lines as rl


def run(folder, off, seed, n=60):   # a load whose reads of up to 511 rows take `off` ms more than 150 + rows, with 40 ms of scatter
    d = Path(folder); d.mkdir(); rnd = random.Random(seed); out = ["sfnx: slot 0 (lane 0) admitted: prompt 211 = 0 reused + 211 read in 865 ms"]
    for k in range(n):
        rows = rnd.randrange(32, 512) if k % 3 else rnd.randrange(600, 4000)
        out.append(f"ds41 bulk: {rows} rows at {1000 * k} in 1 chunks, {150 + rows + (off if rows < 512 else 0) + rnd.gauss(0, 40):.0f} ms, 999 rows/s (their tables' rows 3 ms, 1 before the cards could start)")
    (d / "profile.engine.log").write_text("\n".join(out) + "\n"); return str(d)


def table(*args):
    with contextlib.redirect_stdout(io.StringIO()) as o: rl.main(list(args))
    return o.getvalue()


class Lines(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.at = Path(t.name)

    def test_reads_only_bulk_lines(self):
        self.assertEqual(60, len(rl.reads(run(self.at / "a", 0, 1))))

    def test_finds_the_difference_and_leaves_the_control_alone(self):
        a, b = ",".join(run(self.at / f"a{i}", 0, i) for i in (1, 2)), ",".join(run(self.at / f"b{i}", -60, i) for i in (3, 4))
        small, big = [l for l in table(f"off={a}", f"on={b}", "32-511", "512-4096").splitlines() if "| on |" in l]
        ms = lambda l: [int(x) for x in l.split("|")[-2].replace("ms", "").replace("(", " ").replace("to", " ").split(")")[0].split()]
        d, lo, hi = ms(small); self.assertTrue(-80 < d < -40 and lo < d < hi < 0, small)
        d, lo, hi = ms(big); self.assertTrue(lo < 0 < hi or abs(d) < 25, big)

    def test_same_rows_everywhere_still_works(self):   # nothing to tell the slope from: no line is made up
        self.assertIsNone(rl.difference([(on, 100, 200.0) for on in (0, 1) for _ in range(9)]))

    def test_too_few_reads_say_so(self):
        self.assertIn("too few reads", table(f"off={run(self.at / 'a', 0, 1, 9)}", f"on={run(self.at / 'b', 0, 2, 9)}", "32-511"))

    def test_one_arm_is_refused(self):
        with self.assertRaises(SystemExit): rl.main(["off=/nowhere"])


if __name__ == "__main__": unittest.main()
