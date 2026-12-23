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
# bin/fnx_run: the stand-in's log, changed as FAULT says (python: a function of its lines), the load that FAULT_IN names
LAB = """#!{python}
import os, re, subprocess, sys, time
done = subprocess.run([sys.executable, {stand_in!r}, *sys.argv[1:]], stdout=subprocess.PIPE, text=True)
lines, code = done.stdout.splitlines(), done.returncode
if any(a.startswith("bulk=") for a in sys.argv) == (os.environ.get("FAULT_IN", "rare") == "rare"):
    space = dict(lines=lines, code=code, re=re, time=time)
    exec(os.environ.get("FAULT", ""), space)
    lines, code = space["lines"], space["code"]
print("\\n".join(lines))
sys.exit(code)
"""


class Rare(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        for tree in ("tree", "real"):   # the build the script runs in, and the stand-in in one of its own (it looks for what it needs beside itself)
            (self.dir / tree / "bin").mkdir(parents=True)
            for part in ("src", "tools", "front", "serve", "ref"): (self.dir / tree / part).symlink_to(ROOT / part)
        shutil.copy(HERE / "stand_in.py", self.dir / "real/bin/fnx_run")
        lab = self.dir / "tree/bin/fnx_run"
        lab.write_text(LAB.format(python=sys.executable, stand_in=str(self.dir / "real/bin/fnx_run")))
        lab.chmod(0o755)
        for f in ("held/h_lru.bin", "held/h_rust.bin", "held/h_review.bin", "long/l_13584.bin"):
            (self.dir / "bench" / f).parent.mkdir(parents=True, exist_ok=True)
            (self.dir / "bench" / f).touch()

    def rare(self, fault="", **env):
        """rare.sh's exit code and what it wrote to the summary"""
        out = Path(tempfile.mkdtemp(dir=self.dir))
        shutil.copy(HERE / "lib.sh", out)
        keep = {k: v for k, v in os.environ.items() if not k.startswith("FNX_")}
        done = subprocess.run(["bash", str(HERE / "rare.sh")], cwd=self.dir / "tree", stdout=subprocess.DEVNULL, timeout=300,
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
        self.broken("lane 1 wrote 155 tokens, not 160", cut.format(-1))   # at a temperature, where nothing is compared
        self.broken("lane 0 wrote 155 tokens, not 160", "lines[:] = [x.rsplit(' ', 5)[0] if ' ids lane=0' in x else x for x in lines]")   # all alike

    def test_other_tokens(self):
        self.broken("lane 2 writes something else", "k = [i for i, x in enumerate(lines) if ' ids lane=2' in x][-1]; lines[k] = re.sub(r' \\d+$', ' 1000', lines[k])")

    def test_a_comparison_that_failed_or_is_another(self):
        self.broken("a comparison failed", "lines.append('lanes_decode bulk=x FAILED: rows 1.40 of their size apart'); code = 3")
        self.broken("a comparison failed", "lines[:] = [x.replace('the same bits', 'FAILED') for x in lines]; code = 3", FAULT_IN="parked")
        self.broken("compared ds41 bulk against windows", "lines[:] = [x.replace(', stopped, parked and read on against at once', ' against windows') for x in lines]")

    def test_the_lab_s_exit_code_and_its_time(self):
        self.broken("^rare rc=3 ", "code = 3")   # and a log in which all is well
        self.broken(r"^rare rc=0 [\s\S]*^parked rc=1 ", "code = 1", FAULT_IN="parked")
        slow = self.dir / "slow.sh"
        slow.write_text((HERE / "rare.sh").read_text().replace("LAB_LIMIT=900", "LAB_LIMIT=2"))
        out = Path(tempfile.mkdtemp(dir=self.dir))
        shutil.copy(HERE / "lib.sh", out)
        done = subprocess.run(["bash", str(slow)], cwd=self.dir / "tree", stdout=subprocess.DEVNULL, timeout=300, env=dict(
            {k: v for k, v in os.environ.items() if not k.startswith("FNX_")}, OUT=str(out), BENCH=str(self.dir / "bench"), MODEL="m", FAULT="print('\\n'.join(lines), flush=True); time.sleep(20)"))
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("rare rc=124", (out / "summary.txt").read_text())

    def test_an_arm_that_did_not_do_what_it_is_for(self):
        never = "lines[:] = [re.sub({!r}, {!r}, x) for x in lines]"
        self.broken("ring's tags never began again", never.format(r"begun again \d+ times", "begun again 0 times"))
        self.broken("no graph was refused", never.format(r"\d+ graphs refused", "0 graphs refused"))
        self.broken("no graph was dropped", never.format(r"\d+ dropped", "0 dropped"))
        self.broken("no window ran without", never.format(r"\d+ windows without", "0 windows without"))
        self.broken("took 42 pieces", never.format(r"0 allocations", "42 allocations"))
        self.broken("does not say what it took", "lines[:] = [x for x in lines if 'allocations' not in x]")
        self.broken("ring's tags never began again", "lines[:] = [x for x in lines if 'graphs refused' not in x]")   # an engine that does not say


if __name__ == "__main__":
    unittest.main()
