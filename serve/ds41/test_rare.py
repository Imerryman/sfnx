"""rare.sh has to end with 0 on a lab log that is right and complete, and with something else on every other: its verdict stands for runs nobody reads line by line.
The lab is stand_in.py, which writes the log of a run where all is well, and each case here breaks that log in one way. No card, no model."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# bin/fnx_run: the stand-in's log, changed as FAULT says (python: a function of its lines), the load that FAULT_IN names. The stand-in reads all the sources for
# the settings they know, so what it has once written for the same arguments and settings is kept.
LAB = """#!{python}
import hashlib, os, pathlib, re, subprocess, sys, time
asked = repr((sys.argv[1:], sorted(x for x in os.environ.items() if x[0].startswith("FNX_"))))
kept = pathlib.Path({kept!r}, hashlib.sha1(asked.encode()).hexdigest())
if not kept.exists():
    done = subprocess.run([sys.executable, {stand_in!r}, *sys.argv[1:]], stdout=subprocess.PIPE, text=True)
    if done.returncode: sys.exit(done.returncode)
    kept.write_text(done.stdout)
lines, code = kept.read_text().splitlines(), 0
if any(a.startswith("bulk=") for a in sys.argv) == (os.environ.get("FAULT_IN", "rare") == "rare"):
    space = dict(lines=lines, code=code, re=re, time=time)
    exec(os.environ.get("FAULT", ""), space)
    lines, code = space["lines"], space["code"]
print("\\n".join(lines))
sys.exit(code)
"""


class Rare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.dir)
        for tree in ("tree", "real"):   # the build the script runs in, and the stand-in in one of its own (it looks for what it needs beside itself)
            (cls.dir / tree / "bin").mkdir(parents=True)
            for part in ("src", "tools", "front", "serve", "ref"): (cls.dir / tree / part).symlink_to(ROOT / part)
        shutil.copy(HERE / "stand_in.py", cls.dir / "real/bin/fnx_run")
        lab = cls.dir / "tree/bin/fnx_run"
        lab.write_text(LAB.format(python=sys.executable, stand_in=str(cls.dir / "real/bin/fnx_run"), kept=str(cls.dir)))
        lab.chmod(0o755)
        for f in ("held/h_lru.bin", "held/h_rust.bin", "held/h_review.bin", "long/l_13584.bin"):
            (cls.dir / "bench" / f).parent.mkdir(parents=True, exist_ok=True)
            (cls.dir / "bench" / f).touch()

    def rare(self, fault="", edit=(), **env):
        """rare.sh's exit code and what it wrote to the summary; edit: (old, new) of its text"""
        out = Path(tempfile.mkdtemp(dir=self.dir))
        shutil.copy(HERE / "lib.sh", out)
        keep = {k: v for k, v in os.environ.items() if not k.startswith("FNX_")}
        text = (HERE / "rare.sh").read_text()
        if edit:
            self.assertEqual(text.count(edit[0]), 1)
            text = text.replace(*edit)
        script = out / "work.sh"
        script.write_text(text)
        done = subprocess.run(["bash", str(script)], cwd=self.dir / "tree", stdout=subprocess.DEVNULL, timeout=300,
                              env=dict(keep, OUT=str(out), BENCH=str(self.dir / "bench"), MODEL="model.gguf", FAULT=fault, **env))
        self.said = "".join(f"{f.name}: {f.read_text()[-800:]}\n" for f in sorted(out.glob("*.err")))
        return done.returncode, (out / "summary.txt").read_text()

    def broken(self, says, fault, **env):
        code, summary = self.rare(fault, **env)
        self.assertNotEqual(code, 0, summary)
        self.assertRegex(summary, re.compile(says, re.MULTILINE))
        self.assertIn("NOT AS IT SHOULD BE", summary.splitlines()[-1])

    def test_a_right_log(self):
        code, summary = self.rare()
        self.assertEqual(code, 0, summary + self.said)
        self.assertIn("rare: 24 streams write what their prompt was answered with first, 0 do not", summary)
        self.assertEqual(summary.splitlines()[-1], "rare: all as it should be")

    def test_no_log(self):
        self.broken("run 1 of 13.*not in the log", "lines[:] = []")
        self.broken("run 1 of 1,.*not in the log", "lines[:] = []", FAULT_IN="parked")

    def test_a_log_cut_short(self):
        self.broken("run 7 of 13.*not in the log", "lines[:] = lines[:[i for i, x in enumerate(lines) if 'overall' in x][3]]")
        self.broken("run 13 of 13.*not in the log", "del lines[[i for i, x in enumerate(lines) if 'overall' in x][-1]:]")   # its last run alone
        self.broken("tokens of lanes", "del lines[max(i for i, x in enumerate(lines) if ' ids lane=' in x):]")   # the last lane alone, though all is well before

    def test_a_shorter_answer(self):
        cut = "k = [i for i, x in enumerate(lines) if ' ids lane=' in x][{}]; lines[k] = lines[k].rsplit(' ', 5)[0]"
        self.broken("lane 0 wrote 155 tokens, not 160", cut.format(5))    # beside the first arm's
        self.broken("lane 1 wrote 155 tokens, not 160", cut.format(-1))   # the sampled run on full cards
        self.broken("lane 0 wrote 155 tokens, not 160", "lines[:] = [x.rsplit(' ', 5)[0] if ' ids lane=0' in x else x for x in lines]")   # all alike

    def test_other_tokens(self):
        one = "k = [i for i, x in enumerate(lines) if ' ids lane={}' in x][{}]; lines[k] = re.sub(r' \\d+$', ' 1000', lines[k])"
        self.broken("lane 2 writes something else", one.format(2, -1))
        self.broken("lane 1 writes something else", one.format(1, -1))   # the sampled run on full cards, against the one before it
        # The same other token in every run of three streams: only against the runs of two does it show, and only at temperature 0 are they to be alike. 0 is 0
        # however it is written.
        in_threes = """lanes = 0
for i, x in enumerate(lines):
    if m := re.match(r'lanes_decode \\S+ \\((\\d+) lanes', x): lanes = int(m[1])
    if lanes == 3 and ' ids lane=0:' in x: lines[i] = re.sub(r' \\d+$', ' 1000', x)"""
        for written in ("0", "0.0"):
            zero = ("FNX_BDECODE_TEMP=0 ", f"FNX_BDECODE_TEMP={written} ")
            self.broken("lane 0 writes something else", in_threes, edit=zero)
            self.assertEqual(self.rare(edit=zero)[0], 0)

    def test_a_run_with_nothing_to_hold_it_to(self):
        self.broken("no run before it without FNX_BDECODE_LEAVE_MIB", "", edit=('@FNX_BDECODE_TEMP=0.6 "$two" @FNX_BDECODE_LEAVE_MIB=16', "@FNX_BDECODE_TEMP=0.6 @FNX_BDECODE_LEAVE_MIB=16"))

    def test_a_comparison_that_failed_or_is_another(self):
        self.broken("a comparison failed", "lines.append('lanes_decode bulk=x FAILED: rows 1.40 of their size apart'); code = 3")
        self.broken("a comparison failed", "lines[:] = [x.replace('the same bits', 'FAILED') for x in lines]; code = 3", FAULT_IN="parked")
        self.broken("compared ds41 bulk against windows", "lines[:] = [x.replace(', stopped, parked and read on against at once', ' against windows') for x in lines]")

    def test_the_lab_s_exit_code_and_its_time(self):
        self.broken("^rare rc=3 ", "code = 3")   # and a log in which all is well
        self.broken(r"^rare rc=0 [\s\S]*^parked rc=1 ", "code = 1", FAULT_IN="parked")
        self.broken("^rare rc=124 ", "print('\\n'.join(lines), flush=True); time.sleep(20)", edit=("LAB_LIMIT=900", "LAB_LIMIT=2"))   # all of it is there, and it did not end

    def test_an_arm_that_did_not_do_what_it_is_for(self):
        never = "lines[:] = [re.sub({!r}, {!r}, x) for x in lines]"
        self.broken("ring's tags never began again", never.format(r"begun again \d+ times", "begun again 0 times"))
        self.broken("no graph was refused", never.format(r"\d+ graphs refused", "0 graphs refused"))
        self.broken("no graph was dropped", never.format(r"\d+ dropped", "0 dropped"))
        self.broken("no window ran without", never.format(r"\d+ windows without", "0 windows without"))
        self.broken("took 42 pieces", never.format(r"0 buffers", "42 buffers"))
        self.broken("does not say what it took", "lines[:] = [x for x in lines if 'buffers and graphs' not in x]")
        self.broken("the cards were not full", "lines[:] = [x for x in lines if 'cards are full' not in x]")
        self.broken("the cards were not full", never.format(r"full, 16 /", "full, 700 /"))
        self.broken("ring's tags never began again", "lines[:] = [x for x in lines if 'graphs refused' not in x]")   # an engine that does not say


class Bits(unittest.TestCase):
    """What FNX_BDECODE_BITS=1 has the lab say, held to each other by same_tokens.py: a log in small, one stream reads `N` beside `J`."""

    def said(self, *arms, asked=()):
        """arms: (settings, the bits lane 1's read left or None, the tokens it wrote if not 4 5 6, None: neither lane's are there)"""
        lines = []
        for settings, bits, *wrote in arms:
            lines += [f"lanes_decode set {k}={v}" for k, v in settings.items()]
            if bits: lines += ["lanes_decode bits lane=0: 00000000000000aa", f"lanes_decode bits lane=1: {bits:016x}"]
            lines.append("lanes_decode J.bin>N.bin (2 lanes): prompts read in 0.4 s")
            if wrote != [None]: lines += ["lanes_decode ids lane=0: 1 2 3", f"lanes_decode ids lane=1: {wrote[0] if wrote else '4 5 6'}"]
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "lab.log"
            log.write_text("\n".join(lines) + "\n")
            env = {**{k: v for k, v in os.environ.items() if not k.startswith("FNX_")}, "FNX_BDECODE_TEMP": "0"}
            r = subprocess.run([sys.executable, HERE / "same_tokens.py", str(log), *asked], env=env, capture_output=True, text=True)
        return r.returncode, r.stdout

    def test_the_same_in_every_arm(self):
        code, out = self.said(({}, 7), ({"FNX_DS41_FETCH": 1}, 7), ({"FNX_DS41_NEXT_FIRST": 1}, 7))
        self.assertEqual(code, 0, out)
        self.assertIn("6 reads left the bits of the first with their prompt", out)

    def test_other_bits(self):
        code, out = self.said(({}, 7), ({"FNX_DS41_FETCH": 1}, 8))
        self.assertEqual(code, 1, out)
        self.assertIn("lane 1: its read left other bits; DS41_FETCH=1", out)

    def test_where_they_may_differ(self):
        """The CPU's experts in other pieces, and experts that moved."""
        for settings in ({"FNX_DS41_BULK_BESIDE": 8}, {"FNX_DS41_ADAPT": 1}):
            code, out = self.said(({}, 7), ({}, 7), (settings, 8))
            self.assertEqual(code, 0, out)

    def test_other_tokens_behind_a_read_in_other_pieces(self):
        """Such a read rounds otherwise, so its answer may be another one, but the same one each time."""
        for last, wrong in (("4 5 7", 0), ("4 5 6", 1)):
            code, out = self.said(({}, 7), ({"FNX_DS41_BULK_BESIDE": 8}, 8, "4 5 7"), ({"FNX_DS41_FETCH": 1}, 8, last))
            self.assertEqual(code, wrong, out)
            self.assertEqual("lane 1 writes something else" in out, bool(wrong), out)

    def test_a_log_with_nothing_to_compare(self):
        """No run, or one, which is all there is to hold it to."""
        for runs in ((), (({}, 7),), (({}, None),)):
            code, out = self.said(*runs)
            self.assertEqual(code, 1, out)
            self.assertIn("nothing to compare", out)
        self.assertEqual(self.said(({}, None), ({}, None))[0], 0)

    def test_two_lanes_of_one_run_are_no_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "lab.log"
            run = "lanes_decode J.bin,J.bin (2 lanes): prompts read in 0.4 s\nlanes_decode ids lane=0: 1 2 3\nlanes_decode ids lane=1: 1 2 3\n"
            env = {**{k: v for k, v in os.environ.items() if not k.startswith("FNX_")}, "FNX_BDECODE_TEMP": "0"}
            for text, code in (run, 1), (run * 2, 0):
                log.write_text(text)
                r = subprocess.run([sys.executable, HERE / "same_tokens.py", str(log)], env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, code, r.stdout)

    def test_a_run_without_a_token(self):
        """Nothing is not the same as nothing: a lane that wrote none has not been compared."""
        for last in ("", None):
            code, out = self.said(({}, 7), ({"FNX_DS41_FETCH": 1}, 7, last))
            self.assertEqual(code, 1, out)
            self.assertIn("J.bin>N.bin: no token of " + ("any lane" if last is None else "lane 1"), out)

    def test_a_run_that_does_not_say(self):
        asked = ("3", "@FNX_BDECODE_BITS=1", "J.bin>N.bin")
        self.assertEqual(self.said(({"FNX_BDECODE_BITS": 1}, 7), asked=asked)[0], 0)
        code, out = self.said(({"FNX_BDECODE_BITS": 1}, None), asked=asked)
        self.assertEqual(code, 1, out)
        self.assertIn("does not say what bits", out)


class RowPrices(unittest.TestCase):
    """row_prices.py on windows of 40 ms, 5 more for each row up to the sixth and 8 for each past it."""

    def said(self, *widths):
        windows = " ".join(f"{t}:{40 + 5 * min(t - 1, 5) + 8 * max(0, t - 6)}" for t in widths * 30)
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "lab.log"
            log.write_text(f"lanes_decode times J.bin: {windows}\n")
            return subprocess.run([sys.executable, HERE / "row_prices.py", str(log)], capture_output=True, text=True, check=True).stdout

    def test_windows_of_any_width(self):
        self.assertIn("40.0 ms with one row, 5.00 for each more, 8.00 past the 6th", self.said(1, 2, 4, 6, 8, 9))
        self.assertIn("40.0 ms with one row, 5.00 for each more (none was wider than 4 rows)", self.said(1, 2, 4))
        self.assertIn("8.00 for each more, 8.00 past the 6th", self.said(7, 8, 9))


if __name__ == "__main__":
    unittest.main()
