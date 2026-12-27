"""placement_table.py on made-up holds: what it reads from the lab's lines and the CPU's requests, and that a wrong start is noticed. No card, no model."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement as P
import placement_table as T

RANK = P.ranking(P.read_placement(P.TODAY))
ROOM, CUT = (3000, 2500), 22
HELD = P.residents(RANK, CUT, ROOM)
COLD = [g for g in RANK if g not in HELD]
PAIRS = ["n_think1.bin,n_think2.bin", "n_prose1.bin,n_prose2.bin"]


def hold(folder, start, ms, asked=COLD[:7], windows=40):
    """a run's folder: two pairs of texts in three passes, `asked` wanted of the CPU in every window"""
    folder.mkdir()
    (folder / f"{start}.bin").write_bytes(P.TODAY.read_bytes())
    sha = P.hashlib.sha256(P.TODAY.read_bytes()).hexdigest()[:16]
    (folder / "summary.txt").write_text(f"start {start} {sha}\nplacement rc=0 400 s\n")
    (folder / "args.txt").write_text(f"placement-{start}\n/b\n600\nFNX_STAGES=0-3:0-{CUT},4-7:{CUT}-40 START={start}\n")
    (folder / "placement.err").write_text("".join(f"ds41 budget: card {c} VRAM (device {c}, node 0): weights 1 + {ROOM[c > 3]} resident experts 5 = 6 MiB\n" for c in range(8)))
    log = []
    for name in ("stay", "start", "later"):
        log.append(f"lanes_decode set FNX_DS41_REQUEST_LOG=/out/{name}.txt")
        with open(folder / f"{name}.txt", "w") as f:
            for i, texts in enumerate(PAIRS):
                run = ",".join(f"/bench/placement/{x}" for x in texts.split(","))
                log += [f"lanes_decode {run} (2 lanes, 2 groups interleaved): prompts read in 0.9 s; every lane in: 99.0 tok/s (300 tokens in 9 ms); overall 320 tokens in {ms * (1 + i) * windows:.0f} ms, 80.0 tok/s, "
                        f"{windows} windows, 3.50 rows a window, 1.00 ms a window",
                        f"lanes_decode busy {run}: stage 0 compute 60% wait-cpu 20% draft 0% wait-other-stage 0% idle 0%; stage 1 compute 40% wait-cpu 10% draft 0% wait-other-stage 0% idle 0%; cpu pool busy 30% of 9 ms",
                        f"lanes_decode moves {run}: 4.5 experts a window on stage 0 and 2.5 on stage 1, 0 waited for"]
                print("W 1 0 P 5 6\nR 1 0 3:4", file=f)   # (a prompt's requests are not a window's)
                for tag in range(2, 2 + windows):
                    print(f"W {tag} 0 V 7", *(f"R {tag} {g // P.NE} {g % P.NE}:1" for g in asked), sep="\n", file=f)
    (folder / "placement.log").write_text("\n".join(log) + "\n")
    return folder


class Table(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)

    def one(self, folder, start):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            good = T.one(folder, folder / f"{start}.bin")
        return good, said.getvalue()

    def test_a_hold(self):
        good, said = self.one(hold(self.d / "a", "today", 20), "today")
        self.assertTrue(good, said)
        self.assertIn("0 of them in VRAM by today.bin: as the file says", said)
        r = T.json.loads((self.d / "a/placement.json").read_text())
        self.assertEqual((r["cut"], r["room"], len(r["arms"])), (CUT, list(ROOM), 6))
        arm = r["arms"][0]
        self.assertEqual((arm["kind"], arm["pass"], arm["windows"], arm["ms"], arm["rows"], arm["moves"], arm["wait"]), ("think", "stay", 40, 20.0, 3.5, 7.0, [4.0, 2.0]))
        self.assertEqual(arm["cold"], [sum(g < CUT * P.NE for g in COLD[:7]), sum(g >= CUT * P.NE for g in COLD[:7])])

    def test_another_start(self):
        """an expert that the file has in VRAM is asked of the CPU: the engine has begun with something else"""
        inside = next(iter(HELD))
        good, said = self.one(hold(self.d / "a", "even", 20, asked=[*COLD[:7], inside]), "even")
        self.assertFalse(good)
        self.assertIn("1 of them in VRAM by even.bin: NOT AS THE FILE SAYS", said)
        run = hold(self.d / "b", "even", 20)
        (run / "stay.txt").unlink()
        good, said = self.one(run, "even")
        self.assertFalse(good)
        self.assertIn("NOT CHECKED", said)
        run = hold(self.d / "c", "even", 20)
        (run / "even.bin").write_bytes(P.TODAY.read_bytes()[:-4] + b"\1\0\0\0")
        with self.assertRaises(SystemExit):
            self.one(run, "even")

    def table(self, *holds):
        runs = []
        for i, (start, ms, asked) in enumerate(holds):
            self.one(hold(self.d / str(i), start, ms, asked), start)
            runs.append(T.json.loads((self.d / str(i) / "placement.json").read_text()))
        with contextlib.redirect_stdout(io.StringIO()) as said:
            T.table(runs)
        return said.getvalue()

    def test_both_orders(self):
        said = self.table(("today", 20, COLD[:7]), ("even", 18, COLD[:5]), ("even", 19, COLD[:5]), ("today", 21, COLD[:7]))
        self.assertIn("holds in their order: today, even, even, today", said)
        self.assertEqual(said.count("even against today: -9.8% ms between windows, +- 0.0 over 2 pairs of texts (-9.8 to -9.8%)"), 3, said)   # 18.5 against 20.5

    def test_a_wrong_start_counts_for_nothing(self):
        said = self.table(("today", 20, COLD[:7]), ("even", 18, COLD[:5]), ("even", 5, [*COLD[:5], next(iter(HELD))]))
        self.assertIn("A HOLD WITH even DID NOT START AS ITS FILE SAYS", said)
        self.assertEqual(said.count("even against today: -10.0%"), 3, said)


if __name__ == "__main__":
    unittest.main()
