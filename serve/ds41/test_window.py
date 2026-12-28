"""window.sh has to end with 0 when every test passed and the lab ran as asked, and with something else in every other case: nobody reads its log line by line. The programs are
stand_in.py, which says what a right run says, and each case here changes that in one way. No card, no model."""
import re
import shutil
import subprocess
import sys
import os
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# a program in bin/: the stand-in's lines and exit code, changed as FAULT says (python: a function of `me`, `lines`, `errors`, `code`)
PROGRAM = """#!{python}
import os, pathlib, re, subprocess, sys, time
me = pathlib.Path(sys.argv[0]).name
done = subprocess.run([sys.executable, str(pathlib.Path({real!r}) / me), *sys.argv[1:]], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
space = dict(me=me, args=sys.argv[1:], lines=done.stdout.splitlines(), errors=done.stderr.splitlines(), code=done.returncode, re=re, time=time, pathlib=pathlib)
exec(os.environ.get("FAULT", ""), space)
print("\\n".join(space["lines"])), print("\\n".join(space["errors"]), file=sys.stderr)
sys.exit(space["code"])
"""


class Window(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.dir)
        for tree in ("tree", "real"):
            (cls.dir / tree / "bin").mkdir(parents=True)
            for part in ("src", "tools", "front", "serve", "ref"): (cls.dir / tree / part).symlink_to(ROOT / part)
        for name in {"fnx_run", *re.findall(r"\bbin/(\w+)", (HERE / "window.sh").read_text())}:
            shutil.copy(HERE / "stand_in.py", cls.dir / "real/bin" / name)
            program = cls.dir / "tree/bin" / name
            program.write_text(PROGRAM.format(python=sys.executable, real=str(cls.dir / "real/bin")))
            program.chmod(0o755), (cls.dir / "real/bin" / name).chmod(0o755)
        for f in ("held/h_story.bin", "held/h_lru.bin", "held/h_rust.bin", "held/h_long_py.bin", "long/l_128k.bin", "long/l_13584.bin"):
            (cls.dir / "bench" / f).parent.mkdir(parents=True, exist_ok=True)
            (cls.dir / "bench" / f).touch()

    def window(self, fault="", cards="0,1,2,3,4,5,6,7", **env):
        """window.sh's exit code and what it wrote to the summary"""
        out = Path(tempfile.mkdtemp(dir=self.dir))
        shutil.copy(HERE / "lib.sh", out), shutil.copy(HERE / "env.sh", out)
        keep = {k: v for k, v in os.environ.items() if not k.startswith("FNX_")}
        script = out / "work.sh"   # (in the container its places are /out and /bench)
        script.write_text(re.sub(r"(?<![\w}])/out\b", str(out), (HERE / "window.sh").read_text()).replace("/bench/", f"{self.dir}/bench/"))
        done = subprocess.run(["bash", str(script)], cwd=self.dir / "tree", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300,
                              env={**keep, "OUT": str(out), "BENCH": str(self.dir / "bench"), "PREFIX": str(self.dir / "tree"), "MODELS": "/models", "MODEL": "model.gguf", "CUDA_VISIBLE_DEVICES": cards, "FAULT": fault,
                                   "FNX_BDECODE_TEMP": "0", "FNX_DS41_PROMPT_ROWS": "32", **env})   # (these two: env.sh's)
        said = (out / "summary.txt").read_text() if (out / "summary.txt").exists() else ""
        self.asked = (out / "asked.txt").read_text() if (out / "asked.txt").exists() else ""
        return done.returncode, said + done.stdout[-1500:]

    def right(self, **env):
        code, said = self.window(**env)
        self.assertEqual(code, 0, said[-3000:])
        self.assertNotIn("NOT AS IT SHOULD BE", said)
        return said

    def broken(self, says, fault, **env):
        code, said = self.window(fault, **env)
        self.assertNotEqual(code, 0, said[-3000:])
        self.assertRegex(said, re.compile(says, re.MULTILINE))
        self.assertIn("NOT AS IT SHOULD BE", said)
        return said

    def test_all_well(self):
        said = self.right()
        self.assertIn("settings in the lab: RING ROUTER16 SMALL_CODE MERGE ENGRAM_SHARE SHARE SCORE_SHARE SUM_HALVES", said)
        for arm in ("today's", "all", "all but SMALL_CODE", "all but ENGRAM_SHARE", "all but SHARE", "all but SCORE_SHARE", "all but SUM_HALVES", "all but RING, SHARE", "all but ROUTER16, SHARE", "all but MERGE, SHARE, SCORE_SHARE"):
            self.assertRegex(self.asked, re.compile(rf" {arm}($|;)", re.MULTILINE))
        self.assertIn("BDECODE_TEMP=0.6", self.asked), self.assertIn("RING_TAGS=64", self.asked), self.assertIn("GRAPH_LIMIT=0", self.asked), self.assertIn("PIPE_GROUPS=2", self.asked)
        self.assertRegex(self.asked, r"h_rust,l_128k +all")
        self.right(cards="0,1,2,3,4,5", PARTS="alone", SKIP="none")
        for more in ("h_long_py +today's; .*BULK_ROWS=0", "h_long_py +all; .*BULK_ROWS=0", "h_rust>l_13584 +all; .*BULK_BESIDE=8", "h_rust +all; .*ADAPT=1", "h_rust +today's; .*ADAPT=1"): self.assertRegex(self.asked, more)
        for one in ("RING", "ROUTER16", "SMALL_CODE", "MERGE", "ENGRAM_SHARE", "RING, ROUTER16, MERGE, SHARE", "MERGE, SCORE_SHARE", "SUM_HALVES"): self.assertRegex(self.asked, re.compile(rf" {one}(;|$)", re.MULTILINE))

    def test_the_six_behind_them(self):
        self.right(PARTS="more", SKIP="none", WITH="FNX_DS41_DRAFT_FAST=2")
        for arm in ("today's", "all", "all and more", "all and more; .*DRAFT_FAST=2", "all and more but WITNESS_APART", "all and more but SHARED_PLANES, WEIGHTS_ONCE", "all and more but LOADS_FIRST, WEIGHTS_ONCE", "all and more but WEIGHTS_ONCE",
                    "all and more but SHARE_ONE", "all and more but LEAN_ATTENTION"): self.assertRegex(self.asked, re.compile(rf" {arm}($|;)", re.MULTILINE))
        self.assertNotRegex(self.asked, "[ ,]all; .*DRAFT_FAST"), self.assertNotRegex(self.asked, "but .*DRAFT_FAST")   # (it is set back)
        self.right(PARTS="more", SKIP="none", BUT="none")
        self.assertNotIn("but", self.asked)
        self.right(PARTS="more", SKIP="SHARED_PLANES", BUT="SHARE_ONE")
        self.assertIn("all and more but SHARED_PLANES, WEIGHTS_ONCE;", self.asked), self.assertIn("all and WITNESS_APART, LOADS_FIRST, LEAN_ATTENTION;", self.asked), self.assertNotIn("all and LOADS_FIRST", self.asked)
        said = self.broken("SHARE_ONE failed its test: not in the lab", "if me == 'ds41_share_test' and args[1:] == ['more']: code = 1", PARTS="more")
        self.assertRegex(self.asked, "all and SHARED_PLANES, LOADS_FIRST, LEAN_ATTENTION")

    def test_the_rest_with_them(self):
        self.right(PARTS="rest", SKIP="none", WITH="FNX_DS41_DRAFT_FAST=2")
        for run in ("h_long_py +today's; .*BULK_ROWS=0", "h_long_py +all and more; .*BULK_ROWS=0", "h_rust>l_13584 +all and more; .*BULK_BESIDE=8.*DRAFT_FAST=2", "h_rust +all and more; .*ADAPT=1", "h_rust +today's; .*ADAPT=1",
                    "h_story +all and more; .*RING_TAGS=64"): self.assertRegex(self.asked, run)
        self.broken("the lab ended with 0, not with 1", "if me == 'fnx_run': code = 0", PARTS="rest", SKIP="none")
        # the sampled pair with all fourteen writes what it writes with today's settings
        self.broken("writes something else", "if me == 'fnx_run':\n t = 0\n for i, x in enumerate(lines):\n  if x.startswith('lanes_decode set FNX_BDECODE_TEMP='): t += x.endswith('0.6')\n"
                                             "  if t == 2 and ' ids lane=1' in x: lines[i] = re.sub(r' \\d+$', ' 1000', x); break", PARTS="rest", SKIP="none")

    def test_settings_on_top_of_the_rest(self):
        """window.sh's closing run for three settings: two that may change nothing, one that adds in another order, and the card that asks the CPU comes late"""
        served = dict(PARTS="rest", SKIP="none", LATE="3,40", SAME="ASK_NARROW,ONE_FENCE", WITH="FNX_DS41_ANSWER_SUM=1", ROUNDED="1")
        said = self.right(**served)
        self.assertRegex(said, "scores-today vs kl-with: KL mean .* first choice agrees 680 of 680")
        two = "all and more and ASK_NARROW, ONE_FENCE"
        for run in (rf"h_lru,h_rust +{two}; BDECODE_TEMP=0.6; [^A]*ADAPT=0; ADAPT_RESET=1; BULK_ROWS=4096$", rf"scores +{two}; ADAPT=0; ADAPT_RESET=1; BULK_ROWS=4096$", rf"h_rust +{two}; ADAPT=0; ADAPT_RESET=1; BULK_ROWS=4096$",
                    rf"h_lru,h_rust +{two}; BDECODE_TEMP=0.6; .*ANSWER_SUM=1", rf"scores +{two}; .*ANSWER_SUM=1", rf"h_story +{two}; .*ANSWER_SUM=1.*RING_TAGS=64"): self.assertRegex(self.asked, re.compile(run, re.MULTILINE))
        third = "if me == 'fnx_run':\n t = 0\n for i, x in enumerate(lines):\n  if x.startswith('lanes_decode set FNX_BDECODE_TEMP='): t += x.endswith('0.6')\n  if t == {} and ' ids lane=1' in x: lines[i] = re.sub(r' \\d+$', ' 1000', x); break"
        self.broken("writes something else", third.format(3), **served)   # the sampled pair with the two that may change nothing
        self.right(**{**served, "fault": third.format(4)})                # and with the sum, too: that one is of its own kind, and may write what it likes
        scores = "if me == 'fnx_run':\n f = pathlib.Path([x.split(',')[-1] for x in args if x.startswith('logits=') and '{}' in x][0]); d = bytearray(f.read_bytes()); {}; f.write_bytes(d)"
        self.broken("a given text's scores, same.lgr: not today's", scores.format("scores-same", "d[-1] ^= 1"), **served)
        self.broken("too far from today's", scores.format("kl-with", "[d.__setitem__(slice(28 + 520 * i, 32 + 520 * i), bytes([9, 0, 0, 0])) for i in range(4)]"), **served)   # (four other first choices in 680)
        self.broken("today's to the last bit: what should add in another order was not on", scores.format("kl-with", "d[-1] = 0"), **served)
        self.broken("too far from today's, or not there", "if me == 'fnx_run':\n pathlib.Path([x.split(',')[-1] for x in args if 'kl-with' in x][0]).unlink()", **served)
        for fault, says in (("lines[:] = [x.replace('LATE_CARD=3,40', 'LATE_CARD=1,40') for x in lines]", "the runner was given 1,40, not 3,40"),
                            ("errors[:] = [x.replace('cards 3 7 ask', 'cards 0 4 ask') for x in errors]", "card 3 asks the CPU for nothing, 0 and 4 do"),
                            ("errors[:] = [x.replace('; cards 3 7 ask the CPU', '') for x in errors]", "card 3 asks the CPU for nothing, nobody knows which do"),
                            ("k = [i for i, x in enumerate(errors) if 'window settings' in x][-1]; errors[k] = errors[k].replace(', FNX_DS41_ASK_NARROW', '')", "a card that is late: its Engine had all and more and ONE_FENCE on")):
            self.broken(says, "if me == 'fnx_run':\n " + fault, **served)
        # what is set around the lab would be in every arm: only what is for the whole load may be, and is told
        self.assertRegex(self.right(**served, FNX_STAGES="0-3:0-20,4-7:20-40", FNX_DSPARK_DEVICE="4"), "for the whole load: FNX_DSPARK_DEVICE=4\nfor the whole load: FNX_STAGES=0-3:0-20,4-7:20-40")
        index = "models/original Engram/model.safetensors.index.json"
        self.assertIn(f"for the whole load: FNX_DS41_ENGRAM={index}", self.right(**served, FNX_DS41_ENGRAM=index))
        for name, value in (("FNX_BDECODE_TEMP", "0.6"), ("FNX_DS41_ASK_NARROW", "1"), ("FNX_DS41_ANSWER_SUM", "1"), ("FNX_DS41_RING", "3"), ("FNX_DS41_PROMPT_ROWS", "16")):
            self.broken(f"{name}={value} is set around the lab", "", **{**served, name: value})
            self.assertEqual(self.asked, "")   # (nothing has been run)
        for at, was, now, says in ((0, "answers in 2 parts", "answers in 1 part", "h_story, today's: the CPU's answers came in 1 parts, not 2"),
                                   (-1, "answers in 1 part", "answers in 2 parts", "a card that is late: the CPU's answers came in 2 parts, not 1"),
                                   (-2, "answers in 1 part", "answers in 2 parts", "h_rust, all and more and ASK_NARROW, ONE_FENCE: the CPU's answers came in 2 parts, not 1")):
            self.broken(says, f"if me == 'fnx_run':\n k = [i for i, x in enumerate(errors) if 'ds41 pool: answers' in x][{at}]; errors[k] = errors[k].replace('{was}', '{now}')", **served)
        # a log that says nothing of the parts proves nothing: a fault, unless the lab is told that the build is an old one, and then the summary says so. What it does say has to be right all the same
        silent = "if me == 'fnx_run': errors[:] = [x for x in errors if 'ds41 pool: answers' not in x]"
        self.broken("h_story, today's: its Engine did not say in how many parts the CPU answers", silent, **served)
        self.broken("a card that is late: its Engine did not say in how many parts the CPU answers", silent, **served)
        self.broken("its Engine did not say in how many parts the CPU answers", silent, PARTS="rest", SKIP="none")   # (also where nobody asks for the sum)
        said = self.right(**served, OLD="1", fault=silent)
        self.assertRegex(said, r"NOT PROVEN: in how many parts the CPU answered in (\d+) of \1 Engines")
        self.assertNotIn("NOT PROVEN", self.right(**served, OLD="1"))
        self.broken("the CPU's answers came in 1 parts, not 2", "if me == 'fnx_run': errors[:] = [x.replace('answers in 2 parts', 'answers in 1 part') for x in errors]", **served, OLD="1")
        # each scored text has every size by itself: another arm's do not stand for it
        sizes = "if me == 'fnx_run':\n k = [i for i, x in enumerate(lines) if 'decode logits' in x][{}]; lines[k] = re.sub(r' 1[3-6]:\\S+', '', lines[k])"
        for at, arm in ((0, "today's"), (1, "all and more and ASK_NARROW, ONE_FENCE"), (2, "all and more and ASK_NARROW, ONE_FENCE")): self.broken(f"scores, {arm}: no window of 13, 14, 15, 16 rows", sizes.format(at), **served)
        code, said = self.window(**{**served, "PARTS": "more"})
        self.assertNotEqual(code, 0, said)

    def test_a_reference_for_every_prompt(self):
        """same_tokens.py by itself: a prompt that is answered with settings that may not change a token has to have been answered without them before, greedily"""
        ids = "lanes_decode {} (1 lanes): prompts read\nlanes_decode ids lane=0: 1 2 3\n"
        a, b, on, sum_on = ids.format("a.bin"), ids.format("b.bin"), "lanes_decode set FNX_DS41_ASK_NARROW=1\n", "lanes_decode set FNX_DS41_ANSWER_SUM=1\n"
        cold, warm = "lanes_decode set FNX_BDECODE_TEMP=0\n", "lanes_decode set FNX_BDECODE_TEMP=0.6\n"
        for log, right in ((cold + a + b + on + a + b, True), (cold + a + on + a + b, False),   # b.bin never without it
                           (warm + a + cold + on + a, False), (warm + a + cold + a + on + a, True),   # what was drawn is no reference
                           (cold + a + on + a + sum_on + a, True)):                                    # (another kind of sum writes texts of its own)
            with tempfile.NamedTemporaryFile("w", suffix=".log") as f:
                f.write(log), f.flush()
                done = subprocess.run([sys.executable, str(HERE / "same_tokens.py"), f.name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={k: v for k, v in os.environ.items() if not k.startswith("FNX_")})
            self.assertEqual(done.returncode == 0, right, log + done.stdout)
            self.assertEqual("nobody has answered this prompt before" not in done.stdout, right, log + done.stdout)

    def test_the_tests_alone(self):
        self.right(ONLY="tests")
        self.assertEqual(self.asked, "")
        self.broken("the test share4", "if me == 'ds41_share_test': code = 1", ONLY="tests")

    def test_a_test_that_fails(self):
        said = self.broken("SHARE failed its test: not in the lab", "if me == 'ds41_share_test': code = 1")   # it says PASS, and ended with 1
        self.assertIn("settings in the lab: RING ROUTER16 SMALL_CODE MERGE ENGRAM_SHARE SCORE_SHARE SUM_HALVES", said)
        said = self.broken("MERGE failed its test", "lines[:] = [x.replace('layers: PASS (3 checks)', 'layers: FAILED: 3 of 4 differ') for x in lines]\nif me == 'ds41_merge_test': code = 1")
        self.assertIn("SCORE_SHARE needs MERGE", said), self.assertIn("settings in the lab: RING ROUTER16 SMALL_CODE ENGRAM_SHARE SUM_HALVES", said)
        self.broken("the test order", "if me == 'ds41_kern_test' and args == ['order']: lines[:] = []", ONLY="tests")   # says nothing at all
        self.broken("the test ringb", "if me == 'ds41_ring_test': time.sleep(3); code = 124", ONLY="tests")
        self.broken("the program code", "if me == 'ds41_code_test': code = 1", ONLY="tests")
        # it ends well and says PASS, and has compared nothing; so does a part
        self.broken("RING failed its test", "if me == 'ds41_ring_test': lines[:] = [x.replace('(9 checks)', '(0 checks)') for x in lines]", ONLY="tests")
        self.broken("ROUTER16 failed its test", "if me == 'ds41_kern_test': lines[:] = [x.replace('9 checks', '0 checks') for x in lines]", ONLY="tests")
        self.broken("ENGRAM_SHARE failed its test", "lines[:] = [x.replace('engram: PASS (3 checks)', 'engram: PASS (0 checks)') for x in lines]", ONLY="tests")

    def test_how_the_lab_ends(self):
        self.broken("the lab ended with 3", "if me == 'fnx_run': code = 3", SKIP="none")
        self.broken("the lab ended with 124", "if me == 'fnx_run': print('\\n'.join(lines), flush=True); time.sleep(30)", SKIP="none", HOLD="48")   # all is there, and it did not end
        self.broken("not in the log", "if me == 'fnx_run': lines[:] = []", SKIP="none")
        self.broken("run 46 of 46.*not in the log", "if me == 'fnx_run': del lines[[i for i, x in enumerate(lines) if 'prompts read' in x][-1]:]", SKIP="none")

    def test_other_tokens_and_scores(self):
        ids = "k = [i for i, x in enumerate(lines) if ' ids lane=0' in x]"
        self.broken("writes something else", f"if me == 'fnx_run': {ids}; lines[k[-1]] = re.sub(r' \\d+$', ' 1000', lines[k[-1]])", SKIP="none")
        self.broken("wrote 191 tokens, not 192", f"if me == 'fnx_run': {ids}; lines[k[2]] = lines[k[2]].rsplit(' ', 1)[0]", SKIP="none")
        # the sampled streams: with the new settings they have to write what they write without
        self.broken("writes something else", "if me == 'fnx_run':\n t = 0\n for i, x in enumerate(lines):\n  if x.startswith('lanes_decode set FNX_BDECODE_TEMP='): t += x.endswith('0.6')\n"
                                             "  if t == 2 and ' ids lane=1' in x: lines[i] = re.sub(r' \\d+$', ' 1000', x); break", SKIP="none")
        score = "if me == 'fnx_run':\n f = [a.split(',')[3] for a in args if a.startswith('logits=')]\n p = pathlib.Path(f[-1])\n "
        self.broken("a given text's scores, but-SUM_HALVES.lgr: not today's", score + "p.write_text('others')", SKIP="none")
        self.broken("a given text's scores, but-SUM_HALVES.lgr: not today's", score + "p.unlink()", SKIP="none")

        # every file wrong in the same way, so that they are alike all the same: cut behind a place and within one, a place too many, places without a score; and whole, but one more than asked for
        every = "if me == 'fnx_run':\n for a in args:\n  if a.startswith('logits='): p = pathlib.Path(a.split(',')[3]); b = p.read_bytes(); p.write_bytes({})"
        for wrong in ("b[:20 + 520]", "b[:20 + 520 * 679 + 100]", "b + bytes(520)", "b[:4] + bytes(4) + b[8:20] + bytes(8 * 680)"):
            self.broken(r"today's: 680 places scored and no whole file in scores-today.lgr, of 680", every.format(wrong), SKIP="none")
        self.broken(r"today's: 680 places scored and 681 in scores-today.lgr, of 680", every.format("b[:16] + (681).to_bytes(4, 'little') + b[20:] + bytes(520)"), SKIP="none")
        self.broken(r"today's: 1 places scored and 680 in scores-today.lgr, of 680", "lines[:] = [x.replace(': 680 places', ': 1 places') for x in lines]", SKIP="none")

    def test_what_an_arm_did(self):
        self.broken("its Engine had .* on", "if me == 'fnx_run': errors[:] = [x.replace(', FNX_DS41_SUM_HALVES', '') for x in errors]", SKIP="none")
        self.broken("its Engine did not say", "if me == 'fnx_run': errors[:] = []", SKIP="none")
        # one arm alone without the widest windows: the others' do not make up for it
        self.broken("scores, all but SUM_HALVES: no window of 13, 14, 15, 16 rows$", "k = [i for i, x in enumerate(lines) if 'decode logits' in x]\nif k: lines[k[-1]] = re.sub(r' 1[3-6]:\\S+', '', lines[k[-1]])", SKIP="none")
        self.broken("does not say how many rows", "lines[:] = [x for x in lines if ' times ' not in x]", SKIP="none")
        # the graphs recorded before the first request are the ones that the windows look for; streams that take turns
        self.broken("7 windows did not find the graph recorded for them", "k = [i for i, x in enumerate(lines) if ': 0 graphs captured' in x]\nif k: lines[k[4]] = lines[k[4]].replace(' 0 ', ' 7 ')", SKIP="none")
        self.broken("does not say how many graphs", "lines[:] = [x for x in lines if 'graphs captured' not in x]", SKIP="none")
        self.broken(": 1 groups of streams", "lines[:] = [x.replace(', 2 groups interleaved', '') for x in lines]", SKIP="none")
        # the same tokens in other windows: the planner counts what the last draft pass took, so a row more or less is told, and no fault. Many more windows are one
        times = "k = [i for i, x in enumerate(lines) if ' times ' in x]\nif k: lines[k[-1]] = {}"
        self.assertRegex(self.right(fault=times.format("lines[k[-1]].rsplit(' ', 1)[0]"), SKIP="none"), r"other rows in its windows than the run it is held to \(\d+ there\)")
        self.broken(r"\d+ windows, and \d+ in the run it is held to", times.format("lines[k[-1]] + ' 2:50.00' * lines[k[-1]].count(':50.00')"), SKIP="none")
        never = "lines[:] = [re.sub({!r}, {!r}, x) for x in lines]"
        self.broken("ring's tags never began again", never.format(r"begun again \d+ times", "begun again 0 times"), SKIP="none")
        self.broken("no window ran without", never.format(r"\d+ windows without", "0 windows without"), SKIP="none")

    def test_what_was_asked_for_came(self):
        self.broken("its prompt was not read in windows of 32 rows", "errors[:] = [x.replace('full_windows=70 width=32', 'full_windows=140 width=16') for x in errors]", SKIP="none", PARTS="alone")
        self.broken("no window ran beside the read", "lines[:] = [x.replace('beside it 9 windows', 'beside it 0 windows') for x in lines]", SKIP="none", PARTS="alone")
        self.broken("no expert moved, or none on a card was compared", "lines[:] = [x.replace('8 of the 8 experts', '0 of the 0 experts') for x in lines]", SKIP="none", PARTS="alone")
        self.broken("no expert moved, or none on a card was compared", "lines[:] = [x.replace('20 card slices', '0 card slices') for x in lines]", SKIP="none", PARTS="alone")

    def test_a_card_that_is_late(self):
        late = "if me == 'fnx_run':\n k = [i for i, x in enumerate(lines) if 'LATE_CARD=' in x][0]\n "
        self.broken("the lab ended with 0, not with 1", late + "code = 0", SKIP="none", PARTS="alone")
        self.broken("the lab ended with 1, not with 1 and", late + "errors[:] = [x.replace('P2P sum timed out', 'out of memory') for x in errors]", SKIP="none", PARTS="alone")
        self.broken("cards 0, 2, 3 lost their flag to a window behind it", late + "errors[:] = [x.replace('are through 1 0 1 1', 'are through 0 1 0 0') for x in errors]", SKIP="none", PARTS="alone")
        self.broken("no window was queued behind", late + "errors[:] = [x.replace('when the 1 behind', 'when the 0 behind') for x in errors]", SKIP="none", PARTS="alone")
        self.broken("after it top_tokens gives", late + "errors[:] = [x.replace('top_tokens refuses', 'top_tokens gives') for x in errors]", SKIP="none", PARTS="alone")
        self.broken("not a word of which cards", late + "errors[:] = [x for x in errors if 'ds41 fault' not in x]", SKIP="none", PARTS="alone")
        self.broken("its run came to an end", late + "lines.append('lanes_decode ids lane=0: 1 2 3')", SKIP="none", PARTS="alone")
        self.broken("window 41 failed, not 40", late + "errors[:] = [x.replace('fault: window 40', 'fault: window 41') for x in errors]", SKIP="none", PARTS="alone")
        # the runner took another window than it was asked for, and says so everywhere: only the shell knows better
        self.broken("the runner was given 1,41, not 1,40", late + "lines[:] = [x.replace('LATE_CARD=1,40', 'LATE_CARD=1,41') for x in lines]; errors[:] = [x.replace('window 40', 'window 41').replace('ticket 40', 'ticket 41') for x in errors]",
                    SKIP="none", PARTS="alone")
        self.broken("counted for window 39, not 40", late + "errors[:] = [x.replace('ticket 40 failed', 'ticket 39 failed') for x in errors]", SKIP="none", PARTS="alone")
        self.broken("8 cards' error words and 3 after it, of 8 cards", late + "errors[:] = [re.sub(r'(are through 1 0 1) .*', r'\\1', x) for x in errors]", SKIP="none", PARTS="alone")
        self.broken("2 tokens of the window that failed were given out", late + "errors[:] = [x.replace('failed with 0 of', 'failed with 2 of') for x in errors]", SKIP="none", PARTS="alone")

    def test_what_is_asked_for(self):
        for env in (dict(SKIP="none", ONLY="tests"), dict(PARTS="everything"), dict(SKIP="MERGEE"), dict(SKIP="RING,ROUTER16,SMALL_CODE,MERGE,ENGRAM_SHARE,SUM_HALVES")):
            code, said = self.window(**env)
            self.assertNotEqual(code, 0, said)
        self.right(SKIP="SHARE,SCORE_SHARE")


if __name__ == "__main__":
    unittest.main()
