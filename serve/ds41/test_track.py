"""What track.sh says stands for a run nobody reads line by line: its word by the rule it was given, and no word that counts for a log that is not whole or in which a stream or a
read is another one. The lab is stand_in.py. No card, no model."""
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
A, B, N = "/b/h_js.bin", "/b/h_lru.bin,/b/h_rust.bin", "/b/l_190.bin"


def log(own, between=(1950, 56.0), alone=900, solo=80.0, tracks=(1,)):
    """a lab's lines: a writer and a read alone, then the read beside it between whole windows and on each track; own: (ms, tok/s) there"""
    beside = lambda ms, rate: f"lanes_decode {A}>{N}: lane 1's 191 tokens read in {ms} ms; beside it 9 windows, 99 tokens, {rate} a second, 40 ms at most without one"
    lines = ["lanes_decode set FNX_DS41_BULK_BESIDE=0", "lanes_decode set FNX_DS41_BULK_TRACK=0", f"lanes_decode {A} (1 lanes): prompts read in 0.5 s; overall 200 tokens, {solo} tok/s, 52 windows, 49 ms a window", beside(alone, 0.0),
             "lanes_decode set FNX_DS41_BULK_BESIDE=4", beside(*between)]
    for t in tracks: lines += [f"lanes_decode set FNX_DS41_BULK_TRACK={t}", beside(*own)]
    return "\n".join(lines) + "\n"


class Verdict(unittest.TestCase):
    def said(self, text):
        with tempfile.NamedTemporaryFile("w", suffix=".log") as f:
            f.write(text), f.flush()
            done = subprocess.run([sys.executable, HERE / "track_verdict.py", f.name], capture_output=True, text=True)
        return done.returncode, done.stdout + done.stderr

    def word(self, *a, **k):
        code, out = self.said(log(*a, **k))
        self.assertEqual(code, 0, out)
        return re.findall(r": (GO|STOP|NEITHER)$", out, re.M)

    def test_the_word(self):
        # between windows (900 + 1950 * 56 / 80) / 1950 = 1.1615; the steps are its rule's edges from both sides
        at = lambda work: (1000, round((work * 1000 - 900) / 1000 * 80, 3))   # a read of 1,000 ms that gets so much done together with its writer
        for step, word in (0.155, "GO"), (0.145, "NEITHER"), (0.075, "NEITHER"), (0.065, "STOP"), (-0.2, "STOP"):
            self.assertEqual(self.word(at(1.1615 + step)), [word], step)

    def test_each_form_has_its_own(self):
        self.assertEqual(self.word((1000, 60.0), tracks=(1, 3, 7)), ["GO"] * 3)
        code, out = self.said(log((1000, 60.0), tracks=(5,)))
        self.assertEqual(code, 1, "the word that counts is track 1's: " + out)

    def test_what_is_missing(self):
        whole = log((1000, 60.0))
        for lost in "tokens, 80.0 tok/s", "BULK_TRACK=1", "900 ms", "1950 ms":   # the writer alone; the track; the read alone; today's way
            self.assertNotEqual(self.said("\n".join(l for l in whole.splitlines() if lost not in l))[0], 0, lost)
        self.assertNotEqual(self.said("")[0], 0)

    def test_another_read_is_shown_and_does_not_count(self):
        both = log((1000, 60.0)) + log((9000, 1.0)).replace("l_190", "l_13584")   # (a long read that gains nothing)
        with tempfile.NamedTemporaryFile("w", suffix=".log") as f:
            f.write(both), f.flush()
            for read, words in ("l_190", ["GO"]), ("l_13584", ["STOP"]):
                out = subprocess.run([sys.executable, HERE / "track_verdict.py", f.name, read], capture_output=True, text=True).stdout
                self.assertEqual((re.findall(r": (GO|STOP|NEITHER)$", out, re.M), out.count("l_13584 beside js")), (words, 2), out)

    def test_two_writers_and_two_groups(self):
        text = log((1000, 60.0)).replace(A, B).replace("(1 lanes): prompts", "(2 lanes, 2 groups interleaved): prompts").replace("200 tokens, 80.0", "400 tokens in 5000 ms, 80.0")
        code, out = self.said(text)
        self.assertEqual((code, out.count("beside lru,rust")), (0, 2), out)


class Script(unittest.TestCase):
    """track.sh from end to end"""
    def run_it(self, script="track.sh", change=None, **env):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "tree/bin").mkdir(parents=True), (d / "out").mkdir()
            for part in ("src", "tools", "front", "serve", "ref"): (d / "tree" / part).symlink_to(ROOT / part)
            for f in ("held/h_js.bin", "held/h_review.bin", "held/h_lru.bin", "held/h_rust.bin", "long/l_190.bin", "long/l_13584.bin"):
                (d / "bench" / f).parent.mkdir(parents=True, exist_ok=True), (d / "bench" / f).touch()
            shutil.copy(HERE / "stand_in.py", d / "tree/bin/stand_in.py"), shutil.copy(HERE / "lib.sh", d / "out")
            lab = d / "tree/bin/fnx_run"   # the stand-in's log, one thing in it changed
            lab.write_text(f"#!{sys.executable}\nimport re, subprocess, sys\nr = subprocess.run([sys.executable, {str(d / 'tree/bin/stand_in_lab')!r}, *sys.argv[1:]], capture_output=True, text=True)\n"
                           f"o = r.stdout\n{change or ''}\nsys.stdout.write(o), sys.stderr.write(r.stderr)\nsys.exit(r.returncode)\n")
            (d / "tree/bin/stand_in_lab").write_text((HERE / "stand_in.py").read_text().replace("me, args = pathlib.Path(sys.argv[0]).name,", "me, args = 'fnx_run',"))
            cards = d / "tree/bin/ds41_track_test"
            cards.write_text("#!/bin/bash\necho 'ds41_track_test: 9 windows, which is 1.50 times one after the other'\n[[ $4 == \"$FAILS\" ]] && { echo FAIL; exit 1; }\necho PASS\n".replace("$4", "${3:-none}"))
            for x in lab, cards: x.chmod(0o755)
            keep = {k: v for k, v in os.environ.items() if not k.startswith("FNX_") and k != "CUDA_DEVICE_MAX_CONNECTIONS"}
            done = subprocess.run(["bash", str(HERE / script)], cwd=d / "tree", capture_output=True, text=True, timeout=300,
                                  env=keep | {"OUT": str(d / "out"), "BENCH": str(d / "bench"), "MODEL": "model", "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"} | env)
            return done.returncode, (d / "out/summary.txt").read_text() + done.stderr

    def test_all_is_well(self):
        code, said = self.run_it()
        self.assertEqual(code, 0, said)
        self.assertIn("streams of its own: 1.73 against 1.47, a step of +0.26", said)
        self.assertIn("the word above counts", said)

    def test_a_stream_or_a_read_is_another_one(self):
        for change in (r"o = re.sub(r'(?s)(.*lanes_decode ids lane=0: )\d+', r'\g<1>77777', o)", r"o = re.sub(r'(?s)(.*lanes_decode bits lane=1: )\w', r'\g<1>x', o)",
                       "o = o[:len(o) // 2]", "r.returncode = 3"):
            code, said = self.run_it(change=change)
            self.assertEqual(code, 1, change + said)
            self.assertIn("NOT AS IT SHOULD BE", said, change)

    def test_the_stress(self):
        code, said = self.run_it("track_stress.sh")
        self.assertEqual(code, 0, said)
        for parts, fails, want in ("two", "none", 0), ("two", "shared", 1), ("reads", "shared", 0):   # (a part that was not asked for has no say)
            code, said = self.run_it("track_stress.sh", PARTS=parts, FAILS="none-of-them" if fails == "none" else fails)
            self.assertEqual(code, want, (parts, fails, said))
            self.assertEqual("reads beside others" in said, parts == "reads", said)
        for change, fails in (("o = o.replace(', 0 left other bits', ', 1 left other bits: FAILED', 1)", "x"), ("o = re.sub('lanes_decode moves.*', '', o)", "x"), ("", "shared"), ("", "none")):
            code, said = self.run_it("track_stress.sh", change=change, FAILS=fails)
            self.assertEqual(code, 1, (change, fails, said))
            self.assertIn("NOT AS IT SHOULD BE", said)


if __name__ == "__main__": unittest.main()
