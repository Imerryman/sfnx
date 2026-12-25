"""fixed_final.py on a made-up box: nothing that is missing, crashed, stale or made with other settings than the frozen ones may pass, or throw a contestant out."""
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answers_judge as J
import fixed_final as F
import test_answers_judge as T

LONG = [5, 40, 412]; OWN = [min(n, 128) for n in LONG]; READS = [(120_100 + 1000 * t, 120_900 + 1000 * t) for t in range(3)]
SETTINGS = "FNX_DS41_BULK_ROWS=4096 FNX_DS41_DRAFT_FAST=2 FNX_DS41_POOL_POSITIONS=1179648 FNX_DS41_ADAPT=1 FNX_BATCH_TRACE=1 FNX_MAX_CTX=262144".split()
ARGS = ["--native", "/models/m-00001-of-00009.gguf", "--spec", "5", "--conversation-cache-mib", "6144"]
KNOWN = "FNX_DS41_BULK_ROWS FNX_DS41_DRAFT_FAST FNX_DS41_NEW FNX_DS41_PLACE FNX_DS41_ADAPT FNX_MAX_CTX".split()
write = lambda p, text: (Path(p).parent.mkdir(parents=True, exist_ok=True), Path(p).write_text(text))


@pytest.fixture
def box(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(T, "FIRST", 120_000); monkeypatch.setattr(T, "OWN", OWN); monkeypatch.setattr(T, "READS", READS)
    for f in F.SEALED: write(f"serve/{f}", f"# {f}\n")
    for f in F.MINE: write(f"b19/{f}", f"# {f}\n")
    for f in ("agent_bench.py", "script_bench.py"): write(f"round2/bench/{f}", f"# {f}\n")
    for b in ("b16", "b18"): write(f"{b}/cards8.env", "CARDS=a,b\n")
    for f in ("turns/whole/c.bin", "turns/whole/e.bin", "mixed.py"): write(F.BENCH / f, f)
    for c in "ce": write(F.BENCH / f"places/{c}.cuts", "0 120000\n" + "".join(f"{a} {b}\n" for a, b in READS)); write(F.BENCH / f"places/{c}.own", "".join(f"{n}\n" for n in LONG))
    for s, (f, _, _) in F.TASKS.items(): write(f"round2/bench/{f}/a.json", f"[{len(s)}, \"{s}\"]")
    monkeypatch.setattr(F, "SEALED", {f: F.digest(f"serve/{f}") for f in F.SEALED}); monkeypatch.setattr(F, "PINNED", {f: F.digest(F.BENCH / f) for f in F.PINNED}); monkeypatch.setattr(F, "TASKS", {s: (f, l, F.folder(f"round2/bench/{f}")) for s, (f, l, _) in F.TASKS.items()})
    write("build/bin/sfnx", " ".join(KNOWN + ["FNX_DS41_SERVED"])); write("build/bin/fnx_run", " ".join(KNOWN)); write("build/front/server.py", "giveway_wake = reads_in_order = giveway_times = 0\n")
    write("build/serve/sfnx-ds41-8card.json", json.dumps(dict(exe="bin/sfnx", args=["--native", "m-00001-of-00009.gguf", "--conversation-cache-mib", "6144"], env=dict(CUDA_MODULE_LOADING="EAGER", FNX_DS41_POOL_POSITIONS="983040", FNX_DS41_OLD="1"), port=8097)))
    write("round2/parent.set", "FNX_DS41_BULK_ROWS=4096"); write("round2/parent.cfg", "giveway_wake=true"); write("round2/cal-real/calibration.json", "{}")
    run = "runs/1225-060000-script8-rec-real"; write(f"{run}/ran.env", "\n".join([*SETTINGS, "PATH=/bin", "FNX_REPLIES_OUT=/out/x"]) + "\n"); write(f"{run}/model.txt", "m 1 2\n"); write(f"{run}/script.config.json", json.dumps(dict(giveway_wake=True, reads_in_order=False, args=ARGS))); write(f"{run}/ran.args", "/opt/bin/sfnx " + " ".join(ARGS) + " ")
    for f, t in dict(build="build", names="X Y", **{"load-only": "FNX_DS41_PLACE", "X.set": "FNX_DS41_DRAFT_FAST=3", "Y.set": "FNX_DS41_NEW=1", "Y.cfg": "giveway_times=3"}).items(): write(F.R / f, t + "\n")
    write("chain-after.txt", "# the queue\nother | true\n"); return tmp_path


def end(what, rc, *said, cpus=F.CPUS):   # the launcher's words: which folder it took
    write("log", "".join(f"01:00:00 run x in ds41-hold-7, out /at/b19/runs/{Path(d).name}, limit 9s, host 1 GiB available\n" for d in said) or "01:00:00 cards not idle: 9 MiB\n"); F.end(what, rc, "log", cpus + "\n")


def folder(what, rc, began=None):   # what hold.sh leaves of a run in any case
    M = F.frozen(); at = Path("runs") / f"1225-{len(list(Path('runs').iterdir())):06d}{F.name(what, M)}"; at.mkdir(parents=True)
    write(at / "launcher.txt", f"start {began or time.time()}\nend {time.time() + 1}\n"); write(at / "rc", f"{rc}\n"); write(at / "bin.sha256", f"{M['fnx_run']}  bin/fnx_run\n{M['sfnx']}  bin/sfnx\n"); write(at / "model.txt", "m 1 2\n"); return at


def inputs(at, *files): write(at / "inputs.sha256", "".join(f"{F.digest(F.BENCH / f)}  /bench/{f}\n" for f in files))


def words(w="common", rc=0, answer=T.noise, ends=True, after=None, **how):   # a load of check 1
    F.begin(f"answers:{w}"); M = F.frozen(); at = folder(f"answers:{w}", rc); T.load(at, answer, runs=M["loads"][w]["runs"], flipped=T.STEADY if w == "common" else [0, 0], own=OWN, **how)
    inputs(at, f"final/{w}.env", f"final/{w}.runs", "final/c.cuts", "final/e.cuts", "turns/whole/c.bin", "turns/whole/e.bin"); shutil.copy(F.BENCH / f"final/{w}.env", at / "answers.env")
    if after: after(at)
    if ends: end(f"answers:{w}", rc, at)
    return at


def mixed(n, rc=0, last="ALL AS THE RULE WANTS IT", ends=True, after=None):   # one of check 2
    F.begin(f"mixed:{n}"); M = F.frozen(); at = folder(f"mixed:{n}", rc); c = json.loads(json.dumps(M["configs"][n])); c["env"].update(F.MIXED); c["args"][-1] = "0"; c["log"] = "/out/mixed.engine.log"
    write(at / "mixed.config.json", json.dumps(c)); write(at / "ran.txt", f"{M['sfnx']} /opt/bin/sfnx\n"); write(at / "ran.env", "PATH=/bin\n" + "".join(f"{k}={v}\n" for k, v in c["env"].items())); write(at / "ran.args", "python3 bin/sfnx " + " ".join(c["args"]) + " ")
    write(at / "summary.txt", f"mixed: mix: 124 requests\nmixed: {last}\n"); inputs(at, "mixed.py", f"final/{n}.config.json")
    if after: after(at)
    if ends: end(f"mixed:{n}", rc, at)
    return at


def record(s, rc=0, after=None, cancelled=0):
    F.begin(f"record:{s}"); at = folder(f"record:{s}", rc); shutil.copy("runs/1225-060000-script8-rec-real/ran.env", at / "ran.env"); write(at / "ran.txt", f"{F.frozen()['sfnx']} /opt/bin/sfnx\n"); write(at / "script.engine.log", f"fixed replies written: 90, cancelled: {cancelled}\n")
    write(at / "replies.txt", s); write(at / "cards.txt", "a,b\n"); write(at / "client.txt", "record --set /bench/{} --lengths {}\n".format(*F.TASKS[s])); write(f"round2/clients/{at.name}/script.json", s)
    if after: after(at)
    end(f"record:{s}", rc, at)


def says(what, capsys): rc = F.result(what); return rc, capsys.readouterr().out
def edit(f, a, b): t = Path(f).read_text(); assert a in t; Path(f).write_text(t.replace(a, b))


def test_what_is_frozen(box):
    write(F.R / "Y.set", "FNX_DS41_PLACE=2"); F.freeze(); M = F.frozen()   # Y's is one that only the load of the model reads
    assert M["alone"] == ["Y"] and set(M["loads"]) == {"common", "Y"} and not any("PLACE" in x or "_Y." in x for x in M["loads"]["common"]["runs"]) and M["loads"]["Y"]["env"]["FNX_DS41_PLACE"] == "2"
    e = M["loads"]["common"]["env"]; assert (e["FNX_DS41_ADAPT"], e["FNX_DS41_POOL_POSITIONS"], e["FNX_DS41_DRAFT_FAST"]) == ("1", "262144", "2") and not any("REPLIES" in k for k in e)
    c = json.loads((F.BENCH / "final/Y.config.json").read_text()); assert c["args"] == ARGS and c["exe"] == "bin/sfnx" and c["env"] == dict(x.split("=") for x in SETTINGS) | dict(CUDA_MODULE_LOADING="EAGER", FNX_DS41_PLACE="2") and (c["giveway_wake"], c["giveway_times"]) == (True, 3)
    assert Path("fixed.build").read_text().strip() == str((box / "build").resolve()) and "answers Y" in F.lines(M) and F.lines(M).splitlines()[-1] == "fin-plan | bash b19/fixed_final.sh plan"


@pytest.mark.parametrize("how,words", [
    (lambda: write("serve/hold.sh", "x"), "hold.sh is not the sealed one"), (lambda: write("round2/bench/final-two/b.json", "x"), "task set two is another one"), (lambda: write(F.BENCH / "mixed.py", "x"), "mixed.py is another one"), (lambda: write(F.BENCH / "turns/whole/c.bin", "x"), "c.bin is another one"),
    (lambda: write(F.BENCH / "places/c.own", "5\n40\n413\n"), "c.own is another one"), (lambda: write(F.R / "X.set", "FNX_DS41_NOWHERE=1"), "the build knows no FNX_DS41_NOWHERE"), (lambda: write(F.R / "X.set", "FNX_DS41_ADAPT=0"), "a check sets itself: ask polly"), (lambda: write(F.R / "X.set", "FNX_MAX_CTX=1"), "ask polly"),
    (lambda: write(F.R / "X.set", "FNX_DS41_DRAFT_FAST=2"), "is the parent's own value"), (lambda: write(F.R / "X.set", "FNX_DS41_NEW=2 FNX_DS41_NEW=3"), "or one twice"), (lambda: (write(F.R / "X.set", "FNX_DS41_NEW=1"), write(F.R / "X.cfg", "giveway_times=3")), "have the same set"), (lambda: write(F.R / "X.set", ""), "no setting"),
    (lambda: write(F.R / "names", "X moved"), "missing"), (lambda: (write(F.R / "names", "X moved"), write(F.R / "moved.set", "FNX_DS41_NEW=2")), "names: X moved"), (lambda: write(F.R / "Y.cfg", "giveway_nothing=3"), "the front end knows no giveway_nothing"), (lambda: (F.R / "load-only").unlink(), "missing in round2/final: load-only"), (lambda: Path("round2/cal-real/calibration.json").unlink(), "no calibration yet"), (lambda: write("round2/bench/script_bench.py", "x"), "round2/bench/script_bench.py is not the sealed one"), (lambda: write("b18/cards8.env", "CARDS=b,a\n"), "have other cards"),
    (lambda: edit("runs/1225-060000-script8-rec-real/ran.env", "BULK_ROWS=4096", "BULK_ROWS=1"), "had other settings than round2/parent.set")])
def test_not_frozen(box, how, words):
    how()
    with pytest.raises(F.Stop, match=words): F.freeze()
    assert not list(F.R.glob("freeze-*"))


def test_a_second_freeze(box):
    F.freeze()
    with pytest.raises(F.Stop, match="needs a reason"): F.freeze()
    words(); F.freeze("the build was repaired"); assert F.frozen()["freeze"] == 2 and F.attempts("answers:common") == []   # nothing of the first one counts any more
    write(F.here() / "journal.jsonl", json.dumps(dict(event="begins", what="load:ab", at=1)) + "\n")
    with pytest.raises(F.Stop, match="a scored load has begun"): F.freeze("again")


@pytest.mark.parametrize("f,words", [("build/bin/fnx_run", "fnx_run"), ("build/front/server.py", "server.py"), ("round2/parent.set", "parent.set"), ("b19/bench/mixed.py", "mixed.py"), ("b19/bench/final/X.config.json", "X.config.json"), ("b19/bench/final/common.env", "common.env"), ("round2/bench/final-one/a.json", "final-one"), ("b19/answers.sh", "answers.sh"), ("round2/cal-real/calibration.json", "calibration.json"), ("round2/bench/script_bench.py", "script_bench.py"), ("b18/cards8.env", "cards8.env"), ("fixed.build", "fixed.build")])
def test_changed_behind_the_freeze(box, f, words):
    F.freeze(); write(f, "something else")
    with pytest.raises(F.Stop, match=words): F.begin("answers:common")
    assert F.journal(F.here()) == []


def test_the_seal(box):
    F.freeze(); f = F.here() / "frozen.json"; edit(f, '"FNX_DS41_DRAFT_FAST": "3"', '"FNX_DS41_DRAFT_FAST": "1"')
    with pytest.raises(F.Stop, match="SEAL"): F.frozen()


def test_the_checks_say_passed(box, capsys):
    F.freeze(); capsys.readouterr(); words(answer=lambda w, *a: T.noise("parent" if w == "X" else w, *a)); rc, said = says("answers", capsys); r = json.loads((F.here() / "answers.json").read_text())
    assert rc in (0, 1) and r["sets"]["X"]["state"] == "passed" and "very answers" in said
    mixed("X"); assert says("mixed:X", capsys) == (0, "mixed:X: passed (all as its rule wants it)\n")


def test_a_contestant_whose_own_load_is_missing(box, capsys):
    write(F.R / "Y.set", "FNX_DS41_PLACE=2"); F.freeze(); capsys.readouterr(); words(); rc, said = says("answers", capsys); assert rc == 3 and "answers:Y has not run" in said
    words("Y", answer=T.dear("Y", 0.02)); rc, said = says("answers", capsys); assert rc == 1 and json.loads((F.here() / "answers.json").read_text())["sets"]["Y"]["state"] == "failed"


NOTHING = [   # a load of check 1 that says nothing, whole tables or not
    ("crashed-behind-its-tables", dict(rc=1), "the lab's load ended with 1"), ("out-of-time", dict(rc=124), "ended with 124"), ("not-ended", dict(ends=False), "more runs than the journal knows"), ("another-build", dict(after=lambda d: write(d / "bin.sha256", "00  bin/fnx_run\n11  bin/sfnx\n")), "another build"),
    ("only-fnx_run-is-another", dict(after=lambda d: write(d / "bin.sha256", f"00  bin/fnx_run\n{F.frozen()['sfnx']}  bin/sfnx\n")), "another build"), ("other-settings", dict(after=lambda d: edit(d / "answers.env", "DRAFT_FAST=2", "DRAFT_FAST=1")), "other settings than the frozen ones: FNX_DS41_DRAFT_FAST"),
    ("another-text", dict(after=lambda d: edit(d / "inputs.sha256", F.digest(F.BENCH / "turns/whole/c.bin"), "00")), "other files than the frozen ones"), ("a-text-not-written-down", dict(after=lambda d: write(d / "inputs.sha256", (d / "inputs.sha256").read_text().split("\n")[0] + "\n")), "or doesn't name them all"),
    ("six-files-but-not-these", dict(after=lambda d: edit(d / "inputs.sha256", f"{F.digest(F.BENCH / 'final/c.cuts')}  /bench/final/c.cuts", f"{F.digest(F.BENCH / 'mixed.py')}  /bench/mixed.py")), "or doesn't name them all"), ("no-words-of-the-engine", dict(after=lambda d: (d / "answers.err").unlink()), "answers.err isn't there"),
    ("a-table-that-is-none", dict(after=lambda d: write(d / "c_X.txt", "\x00")), "doesn't come to its end"),
    ("other-model-files", dict(after=lambda d: write(d / "model.txt", "m 1 3\n")), "other model files"), ("the-folder-says-otherwise", dict(after=lambda d: write(d / "rc", "137\n")), "ended with 137, the journal says 0"), ("no-log", dict(after=lambda d: (d / "model.txt").unlink()), "has no model.txt")]


@pytest.mark.parametrize("how,why", [c[1:] for c in NOTHING], ids=[c[0] for c in NOTHING])
def test_check_1_says_nothing(box, capsys, how, why):
    F.freeze(); capsys.readouterr(); words(**how); rc, said = says("answers", capsys)
    assert rc == 3 and why in said and not (F.here() / "answers.json").exists()


def test_a_newer_attempt_that_says_nothing(box, capsys):   # an older one that was whole doesn't stand in for it
    F.freeze(); words(rc=1); F.again("answers:common", "the power went"); capsys.readouterr(); at = words(ends=False); rc, said = says("answers", capsys); assert rc == 3 and "more runs than the journal knows" in said
    end("answers:common", 0, at); assert says("answers", capsys)[0] in (0, 1)
    with pytest.raises(F.Stop, match="says something"): F.again("answers:common", "I don't like it")


def test_the_launcher_refused(box, capsys):
    F.freeze(); F.begin("mixed:X"); end("mixed:X", 3); capsys.readouterr(); rc, said = says("mixed:X", capsys); assert rc == 3 and "the launcher refused (exit code 3)" in said
    folder("mixed:Y", 0, began=time.time() - 1000); F.begin("mixed:Y"); end("mixed:Y", 0); assert F.attempts("mixed:Y")[-1]["run"] is None   # a folder of that name from before isn't this attempt's


def test_one_attempt(box):
    F.freeze(); mixed("X", rc=1, last="NOT AS THE RULE WANTS IT: 2 errors, the first: a ConnectionReset")
    with pytest.raises(F.Stop, match="there is an attempt already"): F.begin("mixed:X")
    with pytest.raises(F.Stop, match="no reason"): F.again("mixed:X", " ")
    F.again("mixed:X", "the server had died"); F.begin("mixed:X"); assert [bool(a["given_up"]) for a in F.attempts("mixed:X")] == [True, False]


WRONG, LOOK = "3 words of others, the first: HERON-1 in 2.4", "2 errors, the first: 1.4 ConnectionResetError"
@pytest.mark.parametrize("how,rc,why", [
    (dict(rc=1, last=f"NOT AS THE RULE WANTS IT: {WRONG}"), 1, "failed (3 words of others"), (dict(rc=1, last="NOT AS THE RULE WANTS IT: 1 answers are not the ones they have alone: 2.4; one prompt read in the same pieces has 2 answers in six lanes"), 1, "failed"),
    (dict(rc=1, last=f"NOT AS THE RULE WANTS IT: {LOOK}"), 3, "could not look at everything"), (dict(rc=1, last=f"NOT AS THE RULE WANTS IT: {WRONG}; {LOOK}"), 3, "could not look"), (dict(rc=1, last="NOT AS THE RULE WANTS IT: a lane has 480 windows with drafts, not 500"), 3, "could not look"),
    (dict(rc=1, last="solo: 12 requests"), 3, "no verdict of its own"), (dict(rc=0, last=f"NOT AS THE RULE WANTS IT: {WRONG}"), 3, "no verdict"), (dict(rc=1), 3, "no verdict"), (dict(rc=137, last=f"NOT AS THE RULE WANTS IT: {WRONG}"), 3, "no verdict"),
    (dict(rc=1, last=f"NOT AS THE RULE WANTS IT: {WRONG}\nmixed: the server ended with -11"), 3, "no verdict"), (dict(after=lambda d: edit(d / "ran.env", "DRAFT_FAST=3", "DRAFT_FAST=2")), 3, "other settings than the frozen ones: FNX_DS41_DRAFT_FAST"), (dict(after=lambda d: edit(d / "ran.args", " 0 ", " 6144 ")), 3, "other arguments"),
    (dict(after=lambda d: edit(d / "mixed.config.json", '"giveway_wake": true', '"giveway_wake": false')), 3, "another config than the frozen one: giveway_wake"), (dict(after=lambda d: write(d / "ran.txt", "00 /opt/bin/sfnx\n")), 3, "another engine ran"), (dict(after=lambda d: (d / "ran.txt").unlink()), 3, "has no ran.txt"),
    (dict(after=lambda d: edit(d / "inputs.sha256", F.digest(F.BENCH / "mixed.py"), "00")), 3, "other files than the frozen ones"), (dict(after=lambda d: write(d / "mixed.config.json", "{")), 3, "missing or broken"), (dict(after=lambda d: write(d / "ran.txt", "")), 3, "nobody saw which")])
def test_check_2(box, capsys, how, rc, why):
    F.freeze(); capsys.readouterr(); mixed("X", **how); was, said = says("mixed:X", capsys); assert was == rc and why in said, said


def ready(answer=T.noise):   # everything that a plan needs
    F.freeze(); words(answer=answer); mixed("X"); mixed("Y"); record("one"); record("two")


@pytest.fixture
def scorer(monkeypatch):   # in place of script_score.py, whose own cases are in fake_runs.py
    def run(a, **_):
        run.asked.append(a[2:]); at = Path(a[4])
        if a[3] == "plan": P = json.loads(at.read_text()); write(a[5], json.dumps(dict(seal="s", sets=P["sets"], builds=P["builds"], loads={f"{i:08x}": dict(set=s, who=w, n=n) for i, (s, w, n) in enumerate((s, w, n) for s in P["sets"] for w in P["builds"] for n in (1, 2))})))
        return type("Done", (), dict(returncode=0))
    run.asked = []; monkeypatch.setattr(F.subprocess, "run", run); return run


def test_the_plan(box, capsys, scorer):
    ready(T.dear("Y", 0.02)); assert F.plan() == 0; P = json.loads((F.here() / "plan.json").read_text())
    assert [json.loads((F.here() / P["answers"][n]).read_text())["state"] for n in "XY"] == ["passed" if json.loads((F.here() / "answers-X.json").read_text())["words"]["state"] == "passed" else "FAILED", "FAILED"]   # whoever has failed is in the plan, with that
    assert "FNX_DS41_DRAFT_FAST=2" in P["builds"]["parent"]["set"].split() and "FNX_REPLIES_CONFIRM=1" in P["builds"]["parent"]["set"] and P["builds"]["Y"] == dict(path=str((box / "build").resolve()), set="FNX_DS41_NEW=1", config=dict(giveway_times=3)) and P["decides"] == "two"
    assert [Path(P["sets"][s][f]).relative_to(box).as_posix() for s in ("one", "two") for f in ("script", "replies")] == ["round2/scripts/one/script.json", "round2/replies/one/replies.txt", "round2/scripts/two/script.json", "round2/replies/two/replies.txt"] and Path("round2/scripts/two/script.json").read_text() == "two"
    q = Path("chain-after.txt").read_text().splitlines(); assert q[0] == "# the queue" and q[1].startswith("fin-01 | bash b19/fixed_final.sh play one parent 1") and q[13] == "other | true" and len(q) == 14
    with pytest.raises(F.Stop, match="is there already"): F.plan()


@pytest.mark.parametrize("how,why", [
    (lambda: (F.freeze(), words(), mixed("X"), record("one"), record("two")), "mixed:Y has not run"), (lambda: (F.freeze(), mixed("X"), mixed("Y"), record("one"), record("two")), "answers:common has not run"), (lambda: (F.freeze(), words(rc=1), mixed("X"), mixed("Y"), record("one"), record("two")), "ended with 1"),
    (lambda: (F.freeze(), words(), mixed("X", rc=1, last=f"NOT AS THE RULE WANTS IT: {LOOK}"), mixed("Y"), record("one"), record("two")), "could not look"), (lambda: (F.freeze(), words(), mixed("X"), mixed("Y"), record("one")), "record:two has not run"), (lambda: (F.freeze(), words(), mixed("X"), mixed("Y"), record("one"), record("two", rc=1)), "record:two: the last attempt"),
    (lambda: (F.freeze(), words(), mixed("X"), mixed("Y"), record("one"), record("two", cancelled=1)), "of no use as a script"), (lambda: (F.freeze(), words(), mixed("X"), mixed("Y"), record("one"), record("two", after=lambda d: edit(d / "ran.env", "BULK_ROWS=4096", "BULK_ROWS=2048"))), "other settings than the checks' parent: FNX_DS41_BULK_ROWS")])
def test_no_plan(box, capsys, scorer, how, why):
    how(); capsys.readouterr(); assert F.plan() == 3 and why in capsys.readouterr().out and not (F.here() / "manifest.json").exists() and len(Path("chain-after.txt").read_text().splitlines()) == 2


def test_no_plan_with_odd_experts(box, capsys, scorer): ready(T.flips(dict(moved=0.3))); assert F.plan() == 4 and "polly first" in capsys.readouterr().out


def test_no_plan_when_a_set_has_changed(box, scorer):
    ready(); write(F.BENCH / "final/X.config.json", "{}")
    with pytest.raises(F.Stop, match="no longer as it was frozen"): F.plan()


def test_the_order():
    M = dict(seal="any", sets=dict(one=0, two=0), builds=dict.fromkeys(["parent", "X", "Y", "Z"])); o = F.order(M); at = {}
    for i, (s, w, n) in enumerate(o, 1): at.setdefault((s, w), []).append(i)
    assert len(set(o)) == 16 and {statistics.fmean(v) for v in at.values()} == {8.5} and [w for s, w, _ in o if s == "one"][::7] == ["parent", "parent"] and o == F.order(M) and any(F.order(dict(M, seal=str(k))) != o for k in range(5))


def scored(k, client=True, ends=True, rc=0, cpus=F.CPUS, laps=()):   # a scored load's attempt. laps: (agent, turn, lap, tokens read) of turns behind a piece, with four agents
    F.begin(f"load:{k}"); at = folder(f"load:{k}", 0); write(at / "script.k.jsonl", "".join(json.dumps(dict(phase="four", who=w, k=t, kind="behind", lap=l, new=n)) + "\n" for w, t, l, n in laps) + json.dumps(dict(end=True)) + "\n")
    if client: write(at / "client.txt", f"play --load {k} --script x\n")
    if ends: end(f"load:{k}", rc, at, cpus=cpus)
    return at


def test_every_attempt_is_accounted_for(box, capsys, scorer):
    ready(); F.plan(); k = F.number("one", "X", 1); scored(k); capsys.readouterr(); assert F.score() == 0 and scorer.asked[-1][-1].endswith("-X-one-1")
    j = F.number("one", "Y", 1); scored(j, client=False); assert F.score() == 3 and "before its number reached the run, and nobody has given it up" in capsys.readouterr().out   # it died before the referee's client had begun
    with pytest.raises(F.Stop, match="there is an attempt already"): F.begin(f"load:{j}")
    F.again(f"load:{j}", "the cards were not idle"); scored(j); assert F.score() == 0 and "the engine was never asked" in capsys.readouterr().out
    i = F.number("two", "Y", 2); F.begin(f"load:{i}"); assert F.score() == 3 and "it has not ended" in capsys.readouterr().out


def test_a_run_nobody_wrote_down(box, capsys, scorer):
    ready(); F.plan(); k = F.number("one", "X", 1); scored(k); at = folder(f"load:{k}", 0); write(at / "client.txt", f"play --load {k} --script x\n"); capsys.readouterr(); assert F.score() == 3 and "the journal doesn't know it" in capsys.readouterr().out


def test_a_scored_load_is_given_up_by_the_sealed_way(box, scorer):
    ready(); F.plan(); k = F.number("one", "X", 1); scored(k); F.again(f"load:{k}", "void: the network"); assert scorer.asked[-1][1] == "replace" and F.attempts(f"load:{k}")[-1]["given_up"]


def test_one_more_load_each(box, scorer):
    ready(); F.plan()
    with pytest.raises(F.Stop, match="no first look"): F.more()
    write(F.here() / "first-look.json", json.dumps(dict(manifest="s", named=["Y", "X"], at=1))); assert F.more().splitlines() == [f"fin-more-{i} | bash b19/fixed_final.sh play {x} 3" for i, x in enumerate(("one X", "one Y", "two Y", "two X"), 1)]
    write(F.here() / "first-look.json", json.dumps(dict(manifest="another", named=["X"], at=1)))
    with pytest.raises(F.Stop, match="another manifest"): F.more()


def test_the_clients_command_line(tmp_path):   # as fixed_run.sh and fixed_side.sh put it together; Python 3.12.3, which the engine's image has, wants its positional words read apart from the options
    import subprocess
    here = Path(__file__).resolve().parent; r = subprocess.run([sys.executable, "-B", str(here / "script_bench.py"), *"play --load x --script /none/script.json four six two one --label script --out".split(), str(tmp_path)], capture_output=True, text=True); assert "/none/script.json" in r.stderr and "unrecognized" not in r.stderr, r.stderr[-300:]


def test_whose_folder_is_it(box):   # the launcher's own word, the journal and the folders have to agree
    F.freeze(); F.begin("mixed:X"); a, b = folder("mixed:X", 0), folder("mixed:X", 0)
    with pytest.raises(F.Stop, match="which folder is this attempt's"): end("mixed:X", 0, a)
    shutil.move(b, "aside")
    with pytest.raises(F.Stop, match="which folder is this attempt's"): end("mixed:X", 0, "1225-another")
    end("mixed:X", 0, a); assert F.attempts("mixed:X")[-1]["run"] == a.name


def test_a_check_that_went_past_the_journal(box, capsys):
    F.freeze(); mixed("X"); b = folder("mixed:X", 1); capsys.readouterr(); rc, said = says("mixed:X", capsys); assert rc == 3 and "more runs than the journal knows" in said and "attempt 1, " in said and f"Not in it: {b.name}, ended with 1" in said and "entry WHAT WHY" in said
    with pytest.raises(F.Stop, match="more runs than the journal knows"): F.again("mixed:X", "let the other one count")   # not before somebody has written down what the other one is
    with pytest.raises(F.Stop, match="the journal knows it"): F.entry("mixed:X", "started by hand", "past", F.attempts("mixed:X")[-1]["run"])
    F.entry("mixed:X", "started by hand while looking for a fault", "past", b.name); assert says("mixed:X", capsys)[0] == 0
    with pytest.raises(F.Stop, match="says something"): F.again("mixed:X", "let the other one count")


def test_a_recording_that_was_made_otherwise(box, capsys, scorer):
    F.freeze(); words(); mixed("X"); mixed("Y"); record("one"); record("two", after=lambda d: write(d / "client.txt", "record --set /bench/final-two --lengths tiny\n")); capsys.readouterr(); assert F.plan() == 3 and "wasn't recorded as planned" in capsys.readouterr().out


def test_the_launcher_says_otherwise_than_the_folder(box, capsys, scorer):   # hold.sh writes its rc before it knows whether the cards came back
    ready(); F.plan(); k = F.number("one", "X", 1); scored(k, rc=4); capsys.readouterr(); assert F.score() == 3 and "it ended with 4, whatever its folder says" in capsys.readouterr().out


def test_an_end_that_nobody_wrote_down(box, capsys):
    F.freeze(); at = mixed("X", ends=False); capsys.readouterr(); assert says("mixed:X", capsys)[0] == 3
    with pytest.raises(F.Stop, match="is no run of this attempt"): F.entry("mixed:X", "the shell was gone", "ended", "0", "1225-another-final1-mixed-X")
    with pytest.raises(F.Stop, match="needs a reason"): F.entry("mixed:X", " ", "ended", "0", at.name)
    F.entry("mixed:X", "the shell was gone, hold.log says rc=0", "ended", "0", at.name); assert "BY HAND" in capsys.readouterr().out; assert says("mixed:X", capsys)[0] == 0
    with pytest.raises(F.Stop, match="has an end already"): F.entry("mixed:X", "again", "ended", "1", at.name)


def test_odd_experts_hold_by_decision(box, capsys, scorer):
    ready(T.flips(dict(moved=0.3))); assert F.plan() == 4; F.entry("answers", "polly, 19:40: it is the text", "holds"); capsys.readouterr(); assert F.plan() == 0; said = capsys.readouterr().out; assert "BY HAND" in said and "polly, 19:40" in said


def test_a_decision_is_for_one_load(box, capsys):
    F.freeze(); words(rc=1, answer=T.flips(dict(moved=0.3))); F.entry("answers", "polly", "holds"); F.again("answers:common", "it had crashed"); words(answer=T.flips(dict(moved=0.3))); assert F.result("answers") == 4


def test_the_lines_got_lost(box, capsys, scorer):
    ready(); F.plan(); capsys.readouterr()
    with pytest.raises(F.Stop, match="fixed_final.sh order"): F.plan()
    assert F.order_lines() == Path("chain-after.txt").read_text().splitlines()[1:13]


def test_it_stops_with_a_word(box):   # as a program: whatever it didn't expect, it decides nothing
    import subprocess
    here = Path(__file__).resolve().parent; run = lambda *a: subprocess.run([sys.executable, "-B", str(here / "fixed_final.py"), *a], capture_output=True, text=True)
    r = run("status"); assert r.returncode == 1 and "nothing is frozen yet" in r.stderr
    write(F.R / "freeze-1/frozen.json", "{"); r = run("result", "answers"); assert r.returncode == 5 and "STOPPED, nothing was decided" in r.stdout and "entry WHAT WHY" in r.stdout


FIRST_LAP = (("a", 9, 0, 40), ("a", 10, 0, 700), ("b", 9, 0, 300), ("b", 10, 0, 1000))
@pytest.mark.parametrize("X,why", [
    ((("a", 9, 1, 40), ("a", 10, 1, 700)), ""), ((), ""), ((("a", 9, 1, 40), ("a", 10, 1, 700), ("a", 9, 2, 40)), ""), ((("a", 9, 1, 48),), ""),   # as the first time; none at all; more laps than the parent; a handful more
    ((("a", 9, 1, 40), ("a", 10, 1, 1300)), "a's turn 10 read 1300 tokens in lap 1, 700 the first time"), ((("a", 9, 1, 40), ("a", 10, 1, 500)), "540 tokens read again in 2 repeated turns, the parent 1 read 740")], ids=["alike", "none", "more-laps", "a-handful", "reads-more-again", "cheaper-than-the-parent"])
def test_laps(box, capsys, scorer, X, why):
    ready(); F.plan(); P = (*FIRST_LAP, ("a", 9, 1, 40), ("a", 10, 1, 700)); scored(F.number("one", "parent", 1), laps=P); scored(F.number("one", "X", 1), laps=(*FIRST_LAP, *X)); capsys.readouterr(); rc = F.score(); said = capsys.readouterr().out
    assert "laps, one, four agents, parent 1: 2 turns repeated, the most by one agent 1 times round; 740 tokens read again, 740 the first time" in said
    if not why: assert rc == 0 and "DIFFER" not in said; return
    assert rc == 6 and why in said and "polly decides first" in said
    F.entry("laps", "polly, 03:00 UTC: too few to matter", "holds"); capsys.readouterr(); assert F.score() == 0 and "polly, 03:00" in capsys.readouterr().out


def test_the_clients_cpus(box, capsys, scorer):
    ready(); F.plan(); scored(F.number("one", "X", 1), cpus="0-71"); capsys.readouterr(); assert F.score() == 3 and "other CPUs than the frozen ones: 0-71" in capsys.readouterr().out


def test_a_recording_with_other_cpus(box, capsys, scorer):
    F.freeze(); words(); mixed("X"); mixed("Y"); record("one"); F.begin("record:two"); at = folder("record:two", 0); end("record:two", 0, at, cpus=""); capsys.readouterr(); assert F.plan() == 3 and "nobody saw which" in capsys.readouterr().out


def test_score_takes_no_folders(box):
    with pytest.raises(F.Stop, match="takes no folders"): F.main(["score", "runs/x"])
