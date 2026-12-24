"""quality.py's rule: what passes it, what does not, and what it does not judge. No model: scores made up here."""
import functools
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RULE, TEXTS = Path(__file__).resolve().parent / "quality.py", ("code", "think", "prose", "agent", "long")


@functools.lru_cache(None)
def scores(shift, turned=0, clear=0, far=0, first=7, places=680):
    """680 places of 64 tokens; the last ten have a clear first choice, the others none. shift: how far every other token's logit is moved up and the others' down; far: at so many places by .2 instead (0.02 nats);
    turned, clear: at so many places without and with a clear first choice the second token is first"""
    data = b"LGR1" + struct.pack("<Iiii", 64, 1, first, places)
    for i in range(places):
        by = .2 if 100 <= i < 100 + far else shift
        logit = [-.1 * t + (by if (t + i) % 2 else -by) + (6 if not t and i >= places - 10 else 0) for t in range(64)]
        lse, order = math.log(sum(map(math.exp, logit)) / .99), list(range(64))   # (a hundredth of the whole outside of them)
        if i < turned or i >= places - clear: order[:2] = 1, 0
        data += struct.pack("<if", 5, lse) + b"".join(struct.pack("<if", t, logit[t]) for t in order)
    return data


class Quality(unittest.TestCase):
    def judged(self, swaps=(300, 700), without=(), **arms):
        """arms: how an arm's scores are made, for all texts (order={...}) or for one of them (order_code={...}); .02 is as far off as the controls are"""
        with tempfile.TemporaryDirectory() as d:
            for text in TEXTS:
                for arm in ("today", "order", "rounded", "all", "moved1", "moved2"):
                    how = {"shift": 0 if arm == "today" else .02, **arms.get(arm, {}), **arms.get(f"{arm}_{text}", {})}
                    if (text, arm) not in without: Path(f"{d}/score-{text}-{arm}.lgr").write_bytes(scores(**how))
            says = lambda on, n: f"ds41 window settings: RING; ring 3\n\nds41_adapt_v1 on={on} started={n} flipped={n} late=0\n"
            quiet = "ds41 window settings: RING; ring 3\n" * 5   # (Engines that score)
            Path(f"{d}/window.err").write_text(says(0, 0) + quiet + "".join(says(1, n - 50) + says(1, n) + quiet for n in swaps) + says(0, 900))
            done = subprocess.run([sys.executable, str(RULE), d], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return done.returncode, done.stdout

    def wants(self, code, verdicts, name="ANSWER_SUM", **how):
        got, said = self.judged(**how)
        self.assertEqual(got, code, said)
        self.assertEqual([l.rsplit(": ", 1)[1] for l in said.splitlines() if l.startswith(name) and l[len(name):].lstrip()[:1].isdigit()], verdicts, said)
        return said

    def test_as_far_as_experts_that_moved(self):
        said = self.wants(0, ["yes"] * 4)
        for name in ("ANSWER_SUM", "rounded sums", "rounded, all"): self.assertIn(f"\n{name}: passed", said)
        self.assertEqual(said.count("its ten largest places"), 35, said)   # (five texts, all five and the four, for five arms)
        self.assertIn("experts swapped before the first control: 300, before the second: 700", said)

    def test_1_the_mean(self):
        controls = {"moved1": {"shift": .077}, "moved2": {"shift": .077}}
        self.wants(1, ["NO", "yes", "yes", "yes"], order={"shift": .08}, **controls)

    def test_2_the_noise_without_the_code(self):
        self.wants(0, ["yes"] * 4, order={"shift": .0217})
        self.wants(1, ["yes", "NO", "yes", "yes"], order={"shift": .0223})
        self.wants(0, ["yes"] * 4, order_code={"shift": .05})

    def test_3_first_choices(self):   # 15 of 3,400 are few enough, 20 are not
        self.wants(0, ["yes"] * 4, order={"turned": 3})
        self.wants(1, ["yes", "yes", "NO", "yes"], order={"turned": 4})

    def test_4_the_tail(self):
        self.wants(1, ["yes", "yes", "yes", "NO"], order_agent={"clear": 1})
        self.wants(0, ["yes"] * 4, order={"far": 3}, moved1={"far": 1}, moved2={"far": 2})
        self.wants(1, ["yes", "yes", "yes", "NO"], order={"far": 4}, moved1={"far": 1}, moved2={"far": 2})
        self.wants(1, ["yes", "yes", "yes", "NO"], order_long={"far": 1})

    def test_the_rounded_sums_own_limit(self):   # each text by itself; it says nothing about ANSWER_SUM
        self.wants(0, ["yes", "yes", "yes", "NO", "NO"], name="rounded sums", rounded_prose={"shift": .15})

    def test_without_the_rounded_scores(self):   # they run behind all that ANSWER_SUM is judged by: if they end the lab, its verdict stands
        said = self.wants(0, ["yes"] * 4, without={("prose", "rounded"), ("long", "all")})
        self.assertIn("rounded sums: CANNOT BE JUDGED: no score-prose-rounded.lgr\n", said)
        self.assertIn("rounded, all: CANNOT BE JUDGED: no score-long-all.lgr\n", said)
        self.wants(1, ["yes", "NO", "yes", "yes"], order={"shift": .0223}, without={("code", "rounded")})

    def test_what_cannot_be_judged(self):
        for how in ({"swaps": ()}, {"swaps": (300,)}, {"swaps": (300, 300)}, {"without": {("prose", "moved2")}}, {"without": {("long", "today")}}, {"order_agent": {"first": 8}}, {"moved1_think": {"shift": 0}},
                    {"moved1": {"shift": .09}}, {"moved2": {"turned": 4}}):
            code, said = self.judged(**how)
            self.assertEqual(code, 2, f"{how}: {said}")
            self.assertIn("CANNOT BE JUDGED", said)


if __name__ == "__main__":
    unittest.main()
