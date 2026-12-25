#!/usr/bin/env bash
# fixed_final.sh STEP (on the host, cd ~/sfnx-test/ds41-bench): round two's final, from the frozen build to the order. fixed_run.sh, script_bench.py and script_score.py stay as they were sealed on 24 December, 22:10 UTC; this only says in which order they are called.
# Behind the freeze the referee makes round2/final/: build (one line: the joint build), names (one line: the contestants), NAME.set for each (one line of NAME=VALUE: its settings over the parent's), NAME.cfg if it has keys of the front end's config, own-load (one line: the contestants with a setting that only the load of the model reads,
# by the engine agent's word: check 1 can't switch those between two runs); and puts the two secret sets into round2/bench/final-one and final-two.
#   check            Is everything there? The build knows every setting; no set repeats the parent's values or another set; the names. It writes fixed.build, and b16/bench/final for the two checks (parent.env from ENV, the engine's environment in a scored load: default the calibration's recording). Changes nothing else.
#   lines            the queue's lines in their order: check 1, check 2 for each contestant, the two recordings, `plan`. They go behind each other into chain-after.txt
#   answers [NAME]   (a line of the queue) check 1: one load, the parent's three ways and each contestant's (answers.sh); with NAME: that one's own load, judged beside the first
#   mixed NAME       (a line of the queue) check 2: the mixed-streams run with NAME's settings (answers_mixed.sh)
#   plan             (a line of the queue) behind the recordings: were both checks made with the sets, the parent and the build as they are now? Then the answers' files, the scripts, the sealed manifest, and the 16 loads' lines right behind this one in the queue, in the order that the seal draws
#   order MANIFEST   prints that order: the names by lot; each set begins and ends with the parent, and everybody's two loads on a set lie as far before the middle of the night as behind it
#   score            who is ahead, or why nobody is (script_score.py score, all loads of the final)
cd ~/sfnx-test/ds41-bench || exit; at=$PWD R=round2/final step=${1:-}; [[ -d $R ]] || { echo "no $R yet"; exit 2; }
build=$(cat $R/build) names=$(cat $R/names) alone=$(cat $R/own-load 2> /dev/null); LOCK=${LOCK:-$HOME/sfnx-test/gpu-test.lock}
hold() { source b16/cards8.env; export CARDS BASE=$at/b16 MEM=${MEM:-244g}; flock -w 7200 "$LOCK" serve/hold.sh "$@" FNX_STAGES=0-3:0-20,4-7:20-40 FNX_DSPARK_DEVICE=4; }
case $step in
    check)
        bad=0; no() { echo "NO: $*"; bad=1; }; [[ -x $build/bin/sfnx && -x $build/bin/fnx_run ]] || no "no programs in $build"
        [[ $(wc -w <<< "$names") -ge 2 && -z $(tr ' ' '\n' <<< "$names" | sort | uniq -d) && " $names " != *" parent "* ]] || no "names: $names"
        env=${ENV:-$(ls -td runs/*-rec-real | head -1)/ran.env}; [[ -s $env ]] || no "no environment of the parent's engine ($env)"
        for x in final-one final-two; do [[ -s round2/bench/$x/set.txt ]] && echo "$x: $(tail -1 "round2/bench/$x/set.txt")" || no "no set round2/bench/$x"; done
        python3 - "$R" "$build" "$names" round2/parent.set "$env" b16/bench/final "$alone" <<'P' || bad=1
import json, re, shutil, subprocess, sys
from pathlib import Path
R, build, names, pset, env, to, alone = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(), *map(Path, sys.argv[4:7]), sys.argv[7].split(); bad = [f"own-load: {n} is no contestant" for n in alone if n not in names]; words = lambda f: dict(x.split("=", 1) for x in f.read_text().split())
parent, ran = words(pset), dict(l.split("=", 1) for l in env.read_text().splitlines() if "=" in l); sets, blob = {}, b"".join((build / "bin" / p).read_bytes() for p in ("sfnx", "fnx_run")) + b"".join(f.read_bytes() for f in (build / "front").glob("*.py"))
bad += [f"the parent's engine ran with {k}={ran.get(k)}, not {v}" for k, v in parent.items() if ran.get(k) != v]
for n in names:
    f = R / f"{n}.set"
    if not f.is_file(): bad.append(f"{n}: no {f}"); continue
    raw = f.read_text().split(); s = sets[n] = words(f)
    if len(raw) != len(s): bad.append(f"{n}: a setting twice")
    if not s: bad.append(f"{n}: no setting of its own")
    for k, v in s.items():
        if not re.fullmatch(r"FNX_[A-Z0-9_]+", k): bad.append(f"{n}: {k}?")
        if not re.search(rb"(?<![A-Za-z0-9_])" + k.encode() + rb"(?![A-Za-z0-9_])", blob): bad.append(f"{n}: the build knows no {k}")
        if ran.get(k) == v: bad.append(f"{n}: {k}={v} is the parent's own value")
same = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if a in sets and sets.get(a) == sets.get(b)]; bad += [f"{a} and {b} have the same set" for a, b in same]
if bad: print("NO:", *bad, sep="\n  "); sys.exit(1)
shutil.rmtree(to, ignore_errors=True); to.mkdir(parents=True); (to / "parent.env").write_text("".join(f"{k}={v}\n" for k, v in sorted(ran.items()) if k.startswith("FNX_") and "_REPLIES_" not in k)); shutil.copy("round2/parent.cfg", to / "parent.cfg")
for n in names:
    for e in ("set", "cfg"):
        if (R / f"{n}.{e}").is_file(): shutil.copy(R / f"{n}.{e}", to)
    print(f"{n}: " + " ".join(f"{k}={v}" + (f" (parent {ran[k]})" if k in ran else "") for k, v in sets[n].items()))
P
        (( bad )) && exit 1; echo "$build" > fixed.build; echo "ready: $(sha256sum "$build/bin/sfnx" | cut -c1-16), $names; a load of their own in check 1: ${alone:-nobody}";;
    lines)
        echo "fin-answers | bash serve/fixed_final.sh answers"; for n in $alone; do echo "fin-answers-$n | bash serve/fixed_final.sh answers $n"; done; for n in $names; do echo "fin-mixed-$n | bash serve/fixed_final.sh mixed $n"; done
        echo "fin-record-one | bash serve/fixed_run.sh record one final-one short"; echo "fin-record-two | bash serve/fixed_run.sh record two final-two real"; echo "fin-plan | bash serve/fixed_final.sh plan";;
    answers) one=$(ls -td runs/*-final-answers 2> /dev/null | head -1)
        if [[ -z ${2:-} ]]; then hold final-answers "$build" "${LIMIT:-4200}" serve/answers.sh "SETS=$(for n in $names; do [[ " $alone " == *" $n "* ]] || printf '%s ' "$n"; done)"; exit; fi
        [[ -n $one ]] || { echo "the parent's load comes first"; exit 1; }; hold "final-answers-$2" "$build" 1500 serve/answers.sh "LOAD=$2" || exit
        runs=("$at/$one"); for n in $alone; do r=$(ls -td runs/*-final-answers-"$n" 2> /dev/null | head -1); [[ -n $r ]] && runs+=("$at/$r"); done
        (cd "$build" && python3 -B "$at/b16/bench/answers_judge.py" "${runs[@]}") | tee "$one/answers-together.txt"; exit "${PIPESTATUS[0]}";;
    mixed) hold "final-mixed-$2" "$build" 1300 serve/answers_mixed.sh "NAME=$2";;
    plan)
        [[ ! -e $R/manifest.json ]] || { echo "there is a manifest already: $R/manifest.json"; exit 1; }
        for s in one two; do r=$(ls -td runs/*-rec-$s | head -1) c=round2/clients/$(basename "$r")
            [[ $(cat "$r/rc") == 0 ]] && grep -qE "fixed replies written: .*cancelled: 0" "$r"/script.engine.log || { echo "the recording $r is of no use"; exit 1; }
            mkdir -p "round2/scripts/$s" "round2/replies/$s"; cp "$c/script.json" "round2/scripts/$s/"; cp "$r/replies.txt" "round2/replies/$s/"; echo "$(realpath "$r")" > "$R/$s.run"; done
        source b16/cards8.env
        python3 - "$R" "$build" "$names" "$CARDS" "$at" <<'P' || exit 1
import hashlib, json, re, sys
from pathlib import Path
R, build, names, cards, at = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(), sys.argv[4], Path(sys.argv[5]); words = lambda f: dict(x.split("=", 1) for x in Path(f).read_text().split()); sfnx = hashlib.sha256((Path(build) / "bin/sfnx").read_bytes()).hexdigest()[:16]
keys = lambda f: {k: json.loads(v) for k, v in words(f).items()} if Path(f).is_file() else {}; runs = sorted((at / "runs").glob("*")); last = lambda end: next((r for r in reversed(runs) if r.name.endswith(end) and (r / "rc").is_file()), None); builds = dict(parent=dict(path=build, set=" ".join(Path("round2/parent.set").read_text().split()) + " FNX_REPLIES_CONFIRM=1", config=keys("round2/parent.cfg"))); answers = {}
env = lambda f: {k: v for k, v in (l.split("=", 1) for l in Path(f).read_text().splitlines() if "=" in l) if k.startswith("FNX_") and "_REPLIES_" not in k}
for s in ("one", "two"):   # the parent of the checks has to be the parent of the loads
    if (a := env(Path((R / f"{s}.run").read_text().strip()) / "ran.env")) != (b := env("b16/bench/final/parent.env")): sys.exit(f"the checks ran with another parent than the recording of set {s}: " + ", ".join(sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))))
# the scoring compares each setting that some set names in every load: so the parent's own value of it has to stand in the plan as well, where its engine has one
builds["parent"]["set"] = " ".join(f"{k}={v}" for k, v in ({k: a[k] for n in names for k in words(R / f"{n}.set") if k in a} | words("round2/parent.set") | dict(FNX_REPLIES_CONFIRM="1")).items())
one = last("-final-answers"); said = json.loads((one / "answers.json").read_text()) if one and (one / "answers.json").is_file() else sys.exit("check 1 has not run")
if said["odd"]: sys.exit("check 1: the moved experts themselves came out odd: nobody is judged before the coordinator has been told")
for n in names:
    builds[n] = dict(path=build, set=" ".join((R / f"{n}.set").read_text().split()), config=keys(R / f"{n}.cfg")); two = last(f"-final-mixed-{n}"); a = said["sets"].get(n)
    if not a or not two: sys.exit(f"{n}: a check has not run")
    where, mine, cfg = Path(a["table"]) if (Path(a["table"]) / "bin.sha256").is_file() else one, R / f"{n}.set", json.loads((two / "own.config.json").read_text())   # (where: the load that check 1 took its answers from, the common one or its own)
    if f"{hashlib.sha256(mine.read_bytes()).hexdigest()}  /bench/final/{n}.set" not in (where / "summary.txt").read_text(errors="replace"): sys.exit(f"{n}: check 1 ran with another set than {mine}")
    if any(cfg["env"].get(k) != v for k, v in words(mine).items()) or any(cfg.get(k) != v for k, v in builds[n]["config"].items()): sys.exit(f"{n}: check 2 ran with another set than {mine}")
    for r in (one, where, two):   # all on the frozen build
        if not re.search(rf"^{sfnx}[0-9a-f]* +\*?bin/sfnx$", (r / "bin.sha256").read_text(), re.M): sys.exit(f"{n}: {r.name} was another build")
    rc = (two / "rc").read_text().strip(); state = "passed" if a["state"] == "passed" and rc == "0" else "FAILED"
    (R / f"answers-{n}.json").write_text(json.dumps(dict(sfnx=sfnx, state=state, words=a | dict(run=one.name), mixed=dict(run=two.name, rc=rc)), indent=1)); answers[n] = f"answers-{n}.json"; print(f"{n}: answers {state} (words {a['state']}, mixed streams rc {rc})")
(R / "plan.json").write_text(json.dumps(dict(kind="score", sets={s: dict(run=(R / f"{s}.run").read_text().strip(), script=f"{at}/round2/scripts/{s}/script.json", replies=f"{at}/round2/replies/{s}/replies.txt") for s in ("one", "two")}, decides="two", client=f"{at}/round2/bench", cards=cards, builds=builds, loads=2, more=1, calibration=f"{at}/round2/cal-real/calibration.json", answers=answers), indent=1))
P
        python3 -B serve/script_score.py plan $R/plan.json $R/manifest.json > $R/loads.txt || { cat $R/loads.txt; exit 1; }; cat $R/loads.txt; cp $R/manifest.json $R/manifest.sealed.json; bash "$0" order $R/manifest.json > $R/order.txt || exit 1
        python3 - $R/order.txt <<'P'
import os, sys
p = "chain-after.txt"; new = open(sys.argv[1]).read().splitlines(); L = open(p).read().split("\n"); i = next((i for i, l in enumerate(L) if " | " in l and not l.startswith("#")), len(L)); L[i:i] = new; open(p + ".new", "w").write("\n".join(L)); os.replace(p + ".new", p); print(f"{len(new)} loads are next in the queue")
P
        ;;
    order) python3 - "$2" <<'P'
import json, random, sys
M = json.load(open(sys.argv[1])); names = [n for n in M["builds"] if n != "parent"]; random.Random(M["seal"]).shuffle(names); half = ["parent", *names]; (a, b), n = M["sets"], 0
for s, who, i in [(a, w, 1) for w in half] + [(b, w, 1) for w in half] + [(b, w, 2) for w in reversed(half)] + [(a, w, 2) for w in reversed(half)]:
    n += 1; print(f"fin-{n:02d} | bash serve/fixed_run.sh play {sys.argv[1]} {s} {who} {i}")
P
        ;;
    score) shift; python3 -B serve/script_score.py score $R/manifest.json "$@" $(python3 - $R/manifest.json <<'P'
import json, re, sys
from pathlib import Path
ids = set(json.load(open(sys.argv[1]))["loads"]); print(*sorted(str(f.parent) for f in Path("runs").glob("*/client.txt") if set(re.findall(r"--load[ =](\S+)", f.read_text())) & ids))
P
);;
    *) sed -n 2,10p "$0"; exit 2;;
esac
