import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafter_given as given
from reply_cuts import END, REPLY, tokens


def bench(at):
    """/bench as the texts need it: the four prompts and two sessions of 150 replies"""
    (at / "held").mkdir(parents=True), (at / "turns/whole").mkdir(parents=True)
    for i, name in enumerate(("rust", "review", "lru", "plan")):
        given.write(at / f"held/h_{name}.bin", [0, given.USER, 40 + i, REPLY])
    rng = random.Random(3)
    for who in "ce":
        ids = list(range(1000, 6000))
        for _ in range(150):
            ids += [given.USER, *(rng.randrange(10, 9000) for _ in range(30)), REPLY, *(rng.randrange(10, 9000) for _ in range(rng.randrange(60, 200))), END]
        given.write(at / f"turns/whole/{who}.bin", ids)


def lab(runs, chance, seed, r20=False):
    """a load's log: each draft of three stands with that chance"""
    rng, out = random.Random(seed), []
    for run in runs:
        paths = run.split(",")
        texts = [[int(x) for x in tokens(p + ".given")] for p in paths]
        n = min(map(len, texts))
        out.append(f"lanes_decode {run} ({len(paths)} lanes): prompts read in 1.0 s; every lane in: 50.0 tok/s, 3.00 rows and 50.00 ms a window (9 windows); overall {n} tokens, 50.0 tok/s, 9 windows, "
                   "50.00 ms a window (verify 45.00), 2.50 tokens a lane a window, drafts 1 of 2")
        out.append(f"lanes_decode {run} ({len(paths)} lanes): every lane in, a window: verify 45.00 ms, drafting {4 if chance else 3}.00 ms (1.00 draft-layer calls), the rest 0.00 ms")
        out += [f"lanes_decode ids lane={i}: " + " ".join(map(str, t[:n])) for i, t in enumerate(texts)]
        for i in range(len(paths)):
            at, said = 0, ""
            while at < n:
                drafts = min(3, n - at - 1)
                kept = next((k for k in range(drafts) if rng.random() > chance), drafts)
                said += f" {2048 + at}:{drafts}b:{kept}"
                at += kept + 1
            out.append(f"lanes_decode kept {run} lane={i}:{said}")
        if r20:
            out.append(f"lanes_decode rings {run}: behind 5 windows of a lane that turned drafts down, of 5, the drafter's rings on 4 cards are the same bytes; a byte turned round shows")
    return "\n".join(out) + "\n"


class Given(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.at = Path(self.dir.name)
        bench(self.at / "bench")
        self.runs = self.said(given.make, self.at / "given", self.at / "bench")[1].split()
        for side in ("off", "on"):
            (self.at / side).mkdir()

    def tearDown(self):
        self.dir.cleanup()

    def said(self, what, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            return what(*args), out.getvalue()

    def judge(self, off, on):
        (self.at / "off/given.log").write_text(off), (self.at / "on/given.log").write_text(on)
        return self.said(given.judge, self.at / "off", self.at / "on")

    def test_the_texts(self):
        self.assertEqual([r.count(",") + 1 for r in self.runs], [1, 1, 2, 2, 3] + [1] * 5 + [2] * 3 + [3] * 2)
        used = {}
        for who in "ce":
            ids = tokens(self.at / f"bench/turns/whole/{who}.bin")
            for i, x in enumerate(ids):
                if x == REPLY:
                    used[tuple(ids[i - given.BEFORE + 1:i + 1])] = ids[i + 1:ids.index(END, i)]
        starts = set()
        for k in range(17):
            prompt, words = tokens(self.at / f"given/s{k:02d}.bin"), tokens(self.at / f"given/s{k:02d}.bin.given")
            self.assertEqual((len(prompt), prompt[-1], len(words)), (2048, REPLY, 1536 if k < 11 else 1024))
            self.assertEqual(words[:60], used[tuple(prompt)][:60])   # (the reply that the session has there)
            self.assertFalse({END, REPLY, given.USER} & set(words))
            starts.add(tuple(words[:60]))
        self.assertEqual(len(starts), 17)
        held = json.loads((Path(given.__file__).parent / "given_held.json").read_text())
        self.assertEqual({k: len(v) for k, v in held.items()}, dict(rust=192, review=192, lru=192, plan=192))

    def test_the_rule(self):
        off, extra = lab(self.runs, 0.8, 1), "lanes_decode set FNX_DS41_DRAFT_HEADS=4\nlanes_decode set FNX_BDECODE_RINGS=1\n"
        rc, said = self.judge(off, "lanes_decode set FNX_DS41_DRAFT_HEADS=0\n" + off + extra + lab(self.runs[:3], 0.8, 2, True))
        self.assertEqual(rc, 0, said)
        self.assertIn("100.00%, at least 99.0%: yes", said)
        self.assertIn("(+- 0.00)", said)
        rc, said = self.judge(off, lab(self.runs, 0.77, 1))
        self.assertEqual(rc, 1, said)
        self.assertIn("at least 99.0%: NO", said)

    def test_the_rule_to_a_draft(self):
        def log(kept):
            return "lanes_decode ids lane=0: " + " ".join(["7"] * 1000) + "\nlanes_decode kept /x/s00.bin lane=0:" + "".join(f" {i * 2}:1b:1" for i in range(kept)) + "".join(
                f" {2 * kept + i}:1b:0" for i in range(1000 - 2 * kept)) + "\n"
        self.assertEqual([self.judge(log(400), log(k))[0] for k in (400, 396, 395)], [0, 0, 1])

    def test_no_figure(self):
        off = lab(self.runs, 0.8, 1)
        self.assertEqual(self.judge(off, lab(self.runs[:-1], 0.8, 1))[0], 2)                 # a run is missing
        self.assertEqual(self.judge(off, off.replace("ids lane=0: ", "ids lane=0: 9 ", 1))[0], 2)   # other words
        self.assertEqual(self.judge(off, "")[0], 2)

    def test_a_load(self):
        log = self.at / "on/given.log"
        extra = "lanes_decode set FNX_DS41_DRAFT_HEADS=4\nlanes_decode set FNX_BDECODE_RINGS=1\n"
        whole = lab(self.runs, 0.8, 1) + extra + lab(self.runs[:3], 0.8, 2, True)
        for text, rc in ((whole, 0), (whole.replace("a byte turned round shows", "a byte turned round DOES NOT SHOW", 1), 1), (whole.replace("on 4 cards", "on 1 cards", 1), 1),
                         (lab(self.runs, 0.8, 1) + extra + lab(self.runs[:3], 0.8, 2), 1), (whole.replace("ids lane=0: ", "ids lane=0: 9 ", 1), 1), (whole.replace(":3b:0", ":3b:1", 1), 1)):
            log.write_text(text)
            self.assertEqual(self.said(given.check, log)[0], rc)


if __name__ == "__main__":
    unittest.main()
