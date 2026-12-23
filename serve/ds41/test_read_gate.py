"""read_gate.py's verdict on tables made up for it: what passes, each rule by itself, and the two signs that the reads themselves are wrong. And read_gate.sh with a lab that fails
though its tables are whole. No card, no model."""
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_gate import read, report
from reply_cuts import END, REPLY, reply_cuts

ARMS = ("FNX_DS41_BULK_COPY=2", "-", "moved", "direct", "FNX_DS41_BULK_LEAST=4096", "FNX_DS41_BULK_SUM32=1", "FNX_DS41_BULK_X=1")
YARD, SET, MOVED, DIRECT, WINDOWS, ROUNDING, CHANGE = range(7)


class ReadGate(unittest.TestCase):
    def verdict(self, change=lambda t, j, cost, kl: None, rows=190, reads=30, arms=ARMS, also=None, edit=lambda lines: None, runs=None, asked=None):
        """A table where every answer is as good as the next, but for what `change(turn, j, costs, kl)` makes of a position: kl[a][b] is KL(a | b). asked: the arms the lab was
        to have, where the table has others."""
        rng, said, n = random.Random(5), [], len(arms)
        lines = ["# made up: a title", *(f"# arm {i} {name}" for i, name in enumerate(arms)), "# reads" + " 32" * reads]
        for turn in range(1, reads + 1):
            for j in range(32):
                base = rng.random()
                cost = [base + (.01 if (j + i) % 2 else -.01) for i in range(n)]
                kl = [[0 if a == b else 1e-3 * (.5 + rng.random()) for b in range(n)] for a in range(n)]
                if n > DIRECT:
                    cost[DIRECT], kl[SET][DIRECT], kl[DIRECT][SET] = cost[SET], 0, 0
                change(turn, j, cost, kl)
                for i in range(n):
                    lines.append(f"{turn} {rows} 1000 {j} {i} 0 {cost[i]:.6f} 0.5 7 1.0 " + " ".join(f"{kl[k][i]:.4e}" for k in range(n)))
        lines.append("# end")
        edit(lines)
        text = "\n".join(lines) + "\n"
        if also == "made":
            return text
        with tempfile.TemporaryDirectory() as d:
            (path := Path(d) / "t").write_text(text)
            rest = []
            if also:
                rest = [Path(d) / "u"]
                rest[0].write_text(also)
            rc = report([path], list(asked or arms), said.append, rest, runs)
        return rc, "\n".join(said)

    def test_a_change_as_good_as_the_engine_with_experts_elsewhere(self):
        rc, said = self.verdict()
        self.assertEqual(rc, 0, said)
        self.assertIn("FNX_DS41_BULK_X=1: cost", said)
        self.assertIn("PASSES", said)
        self.assertIn("the same bits at all 30 reads", said)
        self.assertIn("about as far from the yardstick as from arm 1", said)

    def test_the_same_bits(self):
        def same(t, j, cost, kl): cost[CHANGE], kl[SET][CHANGE], kl[CHANGE][SET] = cost[SET], 0, 0
        rc, said = self.verdict(same)
        self.assertTrue(rc == 0 and "FNX_DS41_BULK_X=1: arm 1's bits: PASSES" in said, said)

    def test_tokens_that_cost_more(self):
        def dear(t, j, cost, kl): cost[CHANGE] += .02
        rc, said = self.verdict(dear)
        self.assertTrue(rc == 1 and "nat more" in said, said)

    def test_farther_from_the_yardstick(self):
        def far(t, j, cost, kl): kl[YARD][CHANGE] *= 1.5
        rc, said = self.verdict(far)
        self.assertTrue(rc == 1 and "as far from the yardstick\n" in said + "\n", said)

    def test_too_many_places_that_differ(self):
        # 4 of 960 positions over 0.1 are more than 3 in 1,000 when arm 2 has none; when it has two they are not
        def four(also):
            def f(t, j, cost, kl):
                if j == 3 and t <= 4: kl[SET][CHANGE] = .2
                if j == 5 and t <= also: kl[SET][MOVED] = .2
            return f
        self.assertEqual(self.verdict(four(0))[0], 1)
        self.assertEqual(self.verdict(four(2))[0], 0)

    def test_one_place_that_differs_a_lot(self):
        # what the KL of 0.70 of 12-23 was: fine where arm 2 leaves arm 1, too, and named where it does not
        def one(moved):
            def f(t, j, cost, kl):
                if (t, j) == (9, 0): kl[SET][CHANGE], kl[SET][MOVED] = .7, moved
            return f
        self.assertEqual(self.verdict(one(.4))[0], 0)
        rc, said = self.verdict(one(1e-3), rows=2300, reads=22)
        self.assertEqual(rc, 1)
        self.assertIn("KL 0.70 at read 9 of file 1, token 0, 2300 rows", said)
        self.assertIn("The gate, longer reads: 22, 704 tokens", said)

    def test_the_windows_side_with_the_yardstick(self):
        def far(t, j, cost, kl):   # arm 1 and all that is made like it stand apart from the two yardsticks
            for a in (YARD, WINDOWS):
                for b in (SET, MOVED, DIRECT, ROUNDING, CHANGE): kl[a][b] = kl[b][a] = .5
        rc, said = self.verdict(far)
        self.assertTrue(rc == 3 and "THE READ IN WINDOWS AGREES WITH THE YARDSTICK" in said, said)

    def test_the_yardstick_stands_alone(self):
        def odd(t, j, cost, kl):
            for b in range(1, 7): kl[YARD][b] = kl[b][YARD] = .5
        rc, said = self.verdict(odd)
        self.assertTrue(rc == 0 and "agrees with arm 1, the yardstick stands alone" in said, said)

    def test_what_a_failed_run_left_is_not_judged(self):
        def gone(lines): del lines[next(i for i, x in enumerate(lines) if x.startswith("9 190 1000 4 6 "))]   # one line of the change
        def cut(lines): del lines[len(lines) // 2:]                                                            # the lab stopped half way
        def no_end(lines): lines.pop()
        def old(lines): lines.remove("# reads" + " 32" * 30)
        for edit, said_so in ((gone, "a line or more at 1 of 960 tokens, the first behind read 9, token 4"), (cut, "its end, the lab did not get there"), (no_end, "its end"),
                              (old, "how many reads it was to have")):
            rc, said = self.verdict(edit=edit)
            self.assertEqual(rc, 3, said)
            self.assertIn("THE GATE IS VOID, no verdict above counts. Not in the table: made up: ", said)
            self.assertIn(said_so, said)
        self.assertEqual(self.verdict(runs=1)[0], 0)
        rc, said = self.verdict(runs=2)
        self.assertTrue(rc == 3 and "1 runs are there and not 2" in said, said)

    def test_a_table_without_a_run_beside_a_whole_one(self):
        with tempfile.TemporaryDirectory() as d:
            whole, other = Path(d) / "whole", Path(d) / "other"
            whole.write_text(self.verdict(also="made"))
            for text, rc in ((whole.read_text(), 0), ("", 3), ("\n", 3), (whole.read_text().split("\n", 1)[1], 3)):   # (the last: its rows are not to pass for the first one's)
                other.write_text(text)
                said = []
                self.assertEqual(report([whole, other], list(ARMS), said.append), rc, said)
                self.assertEqual(f"{other}: a run, there is none in it" in "\n".join(said), rc == 3, said)

    def test_a_change_that_was_asked_for_and_is_in_no_run(self):
        rc, said = self.verdict(asked=(*ARMS, "FNX_DS41_BULK_X=2"))
        self.assertTrue(rc == 3 and "Not in the table: made up: the arms it was asked for, FNX_DS41_BULK_X=2" in said, said)
        rc, said = self.verdict(asked=(*ARMS[:3], *ARMS[4:], "direct"))
        self.assertTrue(rc == 3 and "the arms it was asked for, in their order" in said, said)

    def test_values_that_are_no_numbers(self):
        # they are not over any limit, and so none of the rules would say a word: one in a line of the change, in its cost, its entropy, a KL; one left out; half a line
        at = next(i for i, x in enumerate(self.verdict(also="made").splitlines()) if x.startswith("9 190 1000 4 6 "))
        def put(column, value):
            def f(lines): lines[at] = " ".join(value if i == column else x for i, x in enumerate(lines[at].split()))
            return f
        def short(lines): lines[at] = lines[at].rsplit(" ", 1)[0]
        def half(lines): lines[at] = lines[at][:14]
        for edit in (put(6, "nan"), put(6, "-inf"), put(7, "nan"), put(9, "inf"), put(10, "nan"), put(16, "inf"), put(11, "x"), short, half):
            rc, said = self.verdict(edit=edit)
            self.assertTrue(rc == 3 and "made up: 1 lines with a value that is no number, or without one" in said, said)
        def all_of_it(lines):
            for i, x in enumerate(lines):
                if x.split()[4:5] == ["6"] and x[0] != "#": lines[i] = " ".join([*x.split()[:6], "nan", "0.5", "7", "1.0", *["nan"] * 7])
        rc, said = self.verdict(edit=all_of_it)
        self.assertTrue(rc == 3 and "nothing left to judge. Not in the table: made up: 960 lines with a value that is no number" in said, said)

    def test_the_lab_s_own_table(self):
        # line for line what tools/ds41_contract_test.cpp has the lab's writer make (turns_tables)
        rows = "".join(f"{turn} 190 {4000 * turn} {j} {arm} 0 {1.25 + arm:.6f} 0.5000 7 2.0000 {('0.0000e+00 1.0000e-03', '1.0000e-03 0.0000e+00')[arm]}\n" for turn, j in ((1, 0), (1, 1), (2, 0)) for arm in (0, 1))
        text = ("# ids.bin a.cuts: turn, rows read, tokens held, token behind them, arm, repeat, what the text's next token costs (nat), entropy, first choice, its lead over the second (nat), KL to it "
                "from every arm\n# arm 0 -\n# arm 1 FNX_X=1\n# reads 2 1\n" + rows)
        with tempfile.TemporaryDirectory() as d:
            for end, missing in (("# end\n", 0), ("", 1)):
                (path := Path(d) / "t").write_text(text + end)
                names, titles, at, lacks = read([path], ["-", "FNX_X=1"])
                self.assertEqual((names, titles, len(at), len(lacks)), ({0: "-", 1: "FNX_X=1"}, ["ids.bin a.cuts"], 3, missing), lacks)
            self.assertEqual(at[(1, 2), 0][1], (2.25, .5, 7, 2., 190, [1e-3, 0.]))

    def test_nothing_to_judge(self):
        with self.assertRaises(SystemExit):
            self.verdict(arms=ARMS[:CHANGE])

    def test_the_prices_an_arm_has(self):
        name = "FNX_DS41_BULK_CPU_US=141:65:22.5"
        for arm, rows in ((name, 512), (name + ":8192+FNX_DS41_BULK_QUICK=7", 8192)):
            self.assertIn(f"{arm} (its prices for chunks of up to {rows} rows): cost", self.verdict(arms=(*ARMS[:CHANGE], arm))[1])

    def test_places_that_tip_by_themselves(self):
        def tips(t, j, cost, kl):   # any two arms far apart at a quarter of the places, the one that only rounds otherwise at others than arm 2
            for a in range(7):
                for b in range(7):
                    if a != b and {a, b} != {SET, DIRECT} and (t + j + a + b) % 4 == 0: kl[a][b] = .8
        rc, said = self.verdict(tips)
        self.assertEqual(rc, 3)
        self.assertIn("THE GATE IS VOID (reads of up to 512 rows)", said)
        # the same places for the record: they are listed, and the verdict is the other table's
        rc, said = self.verdict(also=self.verdict(tips, also="made"))
        self.assertEqual(rc, 0, said)
        self.assertIn("For the record, not judged:\nmade up: 30 reads, 960 tokens behind them", said)
        self.assertNotIn("VOID", said)
        def dear(t, j, cost, kl): cost[CHANGE] += .02
        self.assertEqual(self.verdict(dear, also=self.verdict(also="made"))[0], 1)

    def test_a_state_that_does_not_come_back(self):
        def lost(t, j, cost, kl):
            if t == 7: kl[SET][DIRECT] = kl[DIRECT][SET] = 1e-3
        rc, said = self.verdict(lost)
        self.assertTrue(rc == 3 and "OTHER BITS at 1 reads (file, read): [(1, 7)]" in said, said)

    def test_arms_that_are_not_the_gates(self):
        for arms in (ARMS[:3], (*ARMS[:2], "FNX_DS41_BULK_X=2", *ARMS[3:]), (*ARMS[:5], "FNX_DS41_BULK_X=2", ARMS[6])):   # (the last: no control that only rounds)
            with self.assertRaises(SystemExit):
                self.verdict(arms=arms)


class TheScript(unittest.TestCase):
    def run_it(self, code):
        """read_gate.sh as a hold runs it, stand_in.py for the lab: its tables are whole and pass, and then it ends with `code`. -> the script's exit code, and what it wrote down"""
        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as d:
            out, turns, tree = Path(d) / "out", Path(d) / "bench/turns", Path(d) / "tree"
            for x in (out, turns, tree / "bin", tree / "serve"): x.mkdir(parents=True)
            for top in ("src", "tools", "front"): (tree / top).symlink_to(here.parent.parent / top)
            (tree / "serve/ds41").symlink_to(here)
            shutil.copy(here / "stand_in.py", tree / "bin/fnx_run")
            (tree / "bin/fnx_run").chmod(0o755)
            ids = [0] + [x for _ in range(46) for x in [*[7] * 10, REPLY, 9, *[6] * 40, END]]
            for name in "ab": (turns / f"{name}.bin").write_bytes(struct.pack("<I3sIq", 3, b"ids", 1, len(ids)) + struct.pack(f"<{len(ids)}f", *ids))
            for name in ("lib.sh", "read_gate.sh"): (out / name).write_text((here / name).read_text().replace("/out", str(out)).replace("/bench", str(turns.parent)))
            env = {k: v for k, v in os.environ.items() if not k.startswith("FNX_")}
            r = subprocess.run(["bash", str(out / "read_gate.sh")], cwd=tree, env=dict(env, MODEL="none", STAND_IN_RC=str(code)), capture_output=True, text=True, timeout=120)
            return r.returncode, "\n".join(p.read_text() if (p := out / n).exists() else f"no {n}" for n in ("summary.txt", "gate.err")) + r.stderr

    def test_a_lab_that_fails_with_whole_tables(self):
        rc, said = self.run_it(0)
        self.assertEqual(rc, 0, said)
        self.assertEqual(said.count(": PASSES"), 4, said)   # (reads of both lengths in both tables)
        for code in (3, 124):
            rc, said = self.run_it(code)
            self.assertEqual(rc, 3, said)
            self.assertIn(f"THE GATE IS VOID: the lab's rc={code}", said)
            self.assertEqual(said.count(": PASSES"), 4, said)   # (nothing but that code says so)


class ReplyCuts(unittest.TestCase):
    def test_reads_that_end_where_a_reply_begins(self):
        ids = [0, 5, 5]
        for n in (3, 1, 4, 2):   # a user's text, then a reply of n tokens
            ids += [7] * 10 + [REPLY, 9] + [6] * n + [END]
        begins = [i for i, x in enumerate(ids) if x == REPLY]
        cuts = reply_cuts(ids, 0)
        self.assertEqual([read for _, read in cuts], [b + 1 for b in begins])   # (what is held then ends with REPLY)
        self.assertEqual([ids[held] for held, _ in cuts[1:]], [END] * 3)        # (the reply is held but for its last token)
        self.assertEqual(cuts[0][0], 0)
        self.assertEqual(reply_cuts(ids, 1, 3, 2), [(0, begins[1] + 1), (cuts[2][0], begins[3] + 1)])
        self.assertEqual(reply_cuts(ids + [7] * 10 + [REPLY, 9], 0), cuts)   # (a prompt that waits for its reply)
        for first, last in ((4, None), (2, 1), (-1, 2)):
            with self.assertRaises(SystemExit):
                reply_cuts(ids, first, last)


if __name__ == "__main__":
    unittest.main()
