"""line_arms.py phases.jsonl [ON [RULE]]: does the same work take less time with the setting ON ("on") than with "off"?

RULE r15 (if none is said), that card's own limits: with reads of 1,100 to 2,000 tokens the same work at least 3% sooner, with the shorter ones not later, and no writer stands still for more than 0.6 s beside a read in line.
RULE r05: of the prompts in the part "wide", each held to itself in the phases without, the median one takes at least 2% less time beside those who write; and no writer stands still for more than 1.0 s who did not before.
RULE mixed, for the cards that shorten a read and must do no harm beside others (R17, R10): both parts together no more than 1% longer, and no writer stands still for more than 1.0 s.

A part's time (line_lab.py) is the time of the same words and the same reads; a setting's is its phases' mean. "Not later": by no more than two phases of one setting differ in that part, for a time cannot be told more
closely than that. Exit code 0 passed, 1 not, 3 nothing to judge."""
import json
import statistics as st
import sys


def judge(rows, on="on", rule="r15"):
    kinds = ("wide",) if rule == "r05" else ("long", "short")
    by = {(name, kind): [r for r in rows if r["phase"] == name and r["part"] == kind] for name in ("off", on) for kind in kinds}
    if any(len(v) < 2 for v in by.values()) or any(r["words"] != by["off", r["part"]][0]["words"] or {k: len(v) for k, v in r["reads"].items()} != {k: len(v) for k, v in by["off", r["part"]][0]["reads"].items()}
                                                   for v in by.values() for r in v):
        return ["two phases of each at least, with the same work: " + ", ".join(f"{a} {b} {len(v)}" for (a, b), v in by.items())], None
    out, took, apart = [], {}, {}
    for kind in kinds:
        a, b = by["off", kind], by[on, kind]
        took[kind] = 100 * (st.mean(r["s"] for r in b) / st.mean(r["s"] for r in a) - 1)
        apart[kind] = max(100 * (max(r["s"] for r in rs) / min(r["s"] for r in rs) - 1) for rs in (a, b))
        for n in a[0]["reads"]:
            x, y = (st.median(t for r in rs for t in r["reads"][n]) for rs in (a, b))
            out.append(f"{n:>5} tokens: {x:7.0f} ms off, {y:7.0f} {on} ({100 * (y / x - 1):+.1f}%)")
    silence = {name: max(r["silence_ms"] for kind in kinds for r in by[name, kind]) for name in ("off", on)}
    if rule == "r05":
        each = {name: [st.mean(x) for n in by["off", "wide"][0]["reads"] for x in zip(*(r["reads"][n] for r in by[name, "wide"]))] for name in ("off", on)}        # (the same prompts in the same order in every phase)
        less = 100 * (st.median(y / x for x, y in zip(each["off"], each[on])) - 1)
        asked = [(f"the median one of {len(each[on])} prompts takes {less:+.2f}%, asked for -2% (all of them together {100 * (sum(each[on]) / sum(each['off']) - 1):+.2f}%, the same work {took['wide']:+.2f}%, two phases of one "
                  f"setting up to {apart['wide']:.2f}% apart)", less <= -2), (f"a writer's longest silence beside a read {silence[on]:.0f} ms ({silence['off']:.0f} off), 1000 allowed or as long as before", silence[on] <= max(1000, silence["off"]))]
        return out + [f"{'ok  ' if ok else 'NOT '} {what}" for what, ok in asked], all(ok for _, ok in asked)
    if rule == "mixed":
        both = [st.mean(sum(r["s"] for r in by[name, kind]) / len(by[name, kind]) for kind in ("long", "short")) for name in ("off", on)]
        asked = [(f"all of it takes {100 * (both[1] / both[0] - 1):+.2f}% ({took['long']:+.2f}% with the long reads, {took['short']:+.2f}% with the short ones; two phases of one setting are up to {max(apart.values()):.2f}% apart), +1% allowed",
                  both[1] <= 1.01 * both[0]), (f"a writer's longest silence beside a read {silence[on]:.0f} ms ({silence['off']:.0f} off), 1000 allowed", silence[on] <= 1000)]
        return out + [f"{'ok  ' if ok else 'NOT '} {what}" for what, ok in asked], all(ok for _, ok in asked)
    asked = [(f"reads of 1,100 to 2,000 tokens: the same work takes {took['long']:+.2f}% (two phases of one setting are up to {apart['long']:.2f}% apart), asked for -3%", took["long"] <= -3),
             (f"96 to 600 tokens: {took['short']:+.2f}%, not later than the {apart['short']:.2f}% that two phases of one setting are apart", took["short"] <= apart["short"]),
             (f"a writer's longest silence beside a read {silence[on]:.0f} ms ({silence['off']:.0f} off), 600 allowed", silence[on] <= 600)]
    return out + [f"{'ok  ' if ok else 'NOT '} {what}" for what, ok in asked], all(ok for _, ok in asked)


def main():
    on, rule = [*sys.argv[2:], *("on", "r15")[len(sys.argv) - 2:]] if len(sys.argv) < 4 else sys.argv[2:4]
    lines, passed = judge([json.loads(x) for x in open(sys.argv[1])], on, rule)
    print("\n".join(lines + [f"{on} ({rule}): " + {None: "NOTHING TO JUDGE", True: "PASSED", False: "NOT PASSED"}[passed]]))
    return {None: 3, True: 0, False: 1}[passed]


if __name__ == "__main__":
    sys.exit(main())
