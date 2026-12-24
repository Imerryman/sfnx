"""May a setting be used whose answers are not today's to the last bit? The rule, written down on 24 December 2026 at 13:31 UTC, before the run that it judges (quads.sh).

    python3 quality.py FOLDER

FOLDER: score-TEXT-ARM.lgr for five texts of 680 places each (code, thinking, prose, an agent's conversation, a long one) and these arms: today | order (FNX_DS41_ANSWER_SUM) | rounded (FNX_DS41_SUM_QUADS) |
all (both, and FNX_DS41_ANSWER_QUADS) | moved1, moved2: the controls, today's setting again with the experts where one and two bouts of writing have moved them, as they move in every server. window.err: whether
they moved. A place's distance is judge.py's KL from today's scores, with one bin for the tokens outside the 64 best; its noise is the spread of the 64 best tokens' differences.

A setting passes if all four hold:
  1. at most 0.003 nats a place in the mean of the five texts;
  2. the noise, its median over the places of the FOUR texts without the code, at most 1.1 times the mean of the two controls';
  3. the first choice the same at 99.5% of the places of the five texts;
  4. no other first choice at a place where today's leads the second by 50 points of probability or more, and at most 1.5 times as many places above 0.01 nats as the control that has more of them (five texts).
The rounded sums' own limit stays on top: at most 0.003 nats a place in each text by itself. (Whether their distance grows with the layers, the hidden streams say: states-*.bin.)
Why the code does not count for 2: whoever wrote this rule knew its figures for ANSWER_SUM already (noise 0.205 and 0.224, today's own scores against each other 0.205 to 0.238), and it would pass there.
Why 2 is not about the mean of the KL: a few undecided places make that up. Today's own scores of the code are 0.00002 to 0.00033 apart, and a harmless setting would miss a comparison of means 47 times in 100.
That comparison is shown, without a verdict.

Exit code: 0 ANSWER_SUM passed, 1 it did not, 2 cannot be judged: a file is missing or not the same places, the experts did not move, or a control is itself too far off for 1 or 3.
The rounded sums, which run behind everything that ANSWER_SUM is judged by, have verdicts of their own: without their files they cannot be judged, and ANSWER_SUM can. (Changed at 16:40 UTC, before there was a score.)"""
import math
import re
import statistics
import sys
from pathlib import Path

from judge import kl, load

TEXTS, UNSEEN = ("code", "think", "prose", "agent", "long"), ("think", "prose", "agent", "long")
ARMS = {"moved1": "experts moved, 1", "moved2": "experts moved, 2", "order": "ANSWER_SUM", "rounded": "rounded sums", "all": "rounded, all"}
MOST, LOUDER, FIRST, CLEAR, FAR, MORE = .003, 1.1, .995, .5, .01, 1.5


def noise(a, b):
    am, bm = dict(zip(a[2], a[3])), dict(zip(b[2], b[3]))
    both = [am[t] - bm[t] for t in am if t in bm]
    return statistics.pstdev(both) if both else 0.0


def cannot(why):
    print("CANNOT BE JUDGED:", why)
    sys.exit(2)


class Places:
    """a setting's distance from today's scores, place by place"""
    def __init__(self, pairs=()):
        self.kl = [kl(a, b)[0] for a, b in pairs]
        self.noise = [noise(a, b) for a, b in pairs]
        self.turned = [math.exp(a[3][0] - a[1]) - math.exp(a[3][1] - a[1]) for a, b in pairs if a[2][0] != b[2][0]]   # today's lead at the places with another first choice

    def __add__(self, other):
        s = Places()
        s.kl, s.noise, s.turned = self.kl + other.kl, self.noise + other.noise, self.turned + other.turned
        return s

    mean = property(lambda s: sum(s.kl) / len(s.kl))
    same = property(lambda s: 1 - len(s.turned) / len(s.kl))
    far = property(lambda s: sum(x > FAR for x in s.kl))
    clear = property(lambda s: sum(x >= CLEAR for x in s.turned))
    loud = property(lambda s: statistics.median(s.noise))

    def line(self, name, text):
        top = sum(sorted(self.kl)[-10:]) / sum(self.kl) if sum(self.kl) else 0
        print(f"{name:17s} {text:13s} KL {self.mean:.2e}  largest {max(self.kl):.1e}  its ten largest places {top:4.0%}  above {FAR} nats {self.far:2d}  other first choices {len(self.turned):2d} of {len(self.kl)}"
              f" (against a clear one {self.clear})  noise {self.loud:.4f}")


def together(texts):
    s = Places()
    for t in texts: s = s + t
    return s


def bouts(log):
    """how many experts had been swapped when each bout of writing ended: Engines in a row that move experts say so; those that only score say nothing"""
    ends, moving = [], False
    for engine in log.split("ds41 window settings:")[1:]:
        said = re.search(r"ds41_adapt_v1 on=1 started=\d+ flipped=(\d+)", engine)
        if said and moving: ends[-1] = int(said[1])
        elif said: ends.append(int(said[1]))
        moving = bool(said)
    return ends


def main():
    folder, arms = Path(sys.argv[1]), {}
    for arm, name in ARMS.items():
        texts = {}
        missing = [f"score-{text}-{a}.lgr" for text in TEXTS for a in ("today", arm) if not (folder / f"score-{text}-{a}.lgr").exists()]
        if missing and arm in ("rounded", "all"):
            print(f"{name}: CANNOT BE JUDGED: no {', '.join(missing)}")
            continue
        if missing: cannot("no " + ", ".join(missing))
        for text in TEXTS:
            files = [folder / f"score-{text}-{a}.lgr" for a in ("today", arm)]
            (pa, a), (pb, b) = map(load, files)
            if pa != pb or len(a) != 680 or [s[0] for s in a] != [s[0] for s in b]: cannot(f"{files[1].name}: not the same 680 places as today's")
            texts[text] = Places(list(zip(a, b)))
            texts[text].line(name, text)
            if arm.startswith("moved") and not any(texts[text].kl): cannot(f"{files[1].name}: today's very scores, though experts should have moved")
        arms[arm] = {**texts, "five": together(texts.values()), "four": together(texts[t] for t in UNSEEN)}
        arms[arm]["five"].line(name, "all five")
        arms[arm]["four"].line(name, "without code")
    log = folder / "window.err"
    ends = bouts(log.read_text(errors="replace")) if log.exists() else []
    if len(ends) != 2 or not 0 < ends[0] < ends[1]: cannot(f"the experts did not move before each of the two controls (swaps by then: {ends})")
    print(f"experts swapped before the first control: {ends[0]}, before the second: {ends[1]}")
    controls = [arms["moved1"], arms["moved2"]]
    for c in controls:
        if c["five"].mean > MOST or c["five"].same < FIRST: cannot(f"a control is itself too far off: {c['five'].mean:.1e} nats a place, first choice the same at {c['five'].same:.2%}")
    theirs, most_far = sum(c["four"].loud for c in controls) / 2, max(c["five"].far for c in controls)
    passed = {}
    for arm in (a for a in ("order", "rounded", "all") if a in arms):
        five, four = arms[arm]["five"], arms[arm]["four"]
        rule = [(f"at most {MOST} nats a place: {five.mean:.2e}", five.mean <= MOST),
                (f"noise without the code at most {LOUDER} times the controls': {four.loud:.4f} against {theirs:.4f}, {four.loud / theirs if theirs else 0:.3f} times", four.loud <= LOUDER * theirs),
                (f"first choice the same at {FIRST:.1%}: {five.same:.2%}", five.same >= FIRST),
                (f"none against a clear one: {five.clear}; places above {FAR} nats at most {MORE} times the controls' {most_far}: {five.far}", five.clear == 0 and five.far <= MORE * most_far)]
        if arm != "order":
            worst = max(TEXTS, key=lambda t: arms[arm][t].mean)
            rule.append((f"the rounded sums' own limit, {MOST} nats a place in every text: {arms[arm][worst].mean:.2e} in '{worst}'", arms[arm][worst].mean <= MOST))
        for i, (what, holds) in enumerate(rule): print(f"{ARMS[arm]:13s} {i + 1}. {what}: {'yes' if holds else 'NO'}")
        print(f"{ARMS[arm]:13s} (no verdict: KL in the mean {five.mean:.2e}, the controls' {controls[0]['five'].mean:.2e} and {controls[1]['five'].mean:.2e})")
        passed[arm] = all(holds for _, holds in rule)
        print(f"{ARMS[arm]}: {'passed' if passed[arm] else 'NOT PASSED'}")
    sys.exit(not passed["order"])


if __name__ == "__main__": main()
