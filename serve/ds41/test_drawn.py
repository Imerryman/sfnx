"""drawn.sh has to end with 0 when all it asks for is so, and with something else otherwise. The programs are made up here; no card, no model."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PROGRAM = '''#!{python}
import os, sys
sys.path.insert(0, {here!r}); sys.dont_write_bytecode = True
me, fault, env = os.path.basename(sys.argv[0]), os.environ.get("FAULT", ""), dict(os.environ)
if me.startswith("ds41_dspark"):
    print("  FAIL the law of the drawn tokens" if "undone" in me else "  ds41_dspark_test: 9 checks, 0 failed")
    sys.exit(int(("undone" in me) != (fault == me)))
draw = env.get("FNX_DS41_DRAW") == "1" and fault != "the switch does nothing"
name = "before" if me.endswith("before") else "on" if env.get("FNX_DS41_DRAW") == "1" else "off"
for run in sys.argv[5:]:   # (MODEL lanes_decode block N RUN...)
    if run[0] == "@": env.update([run[1:].split("=", 1)]); continue
    hot = env.get("FNX_BDECODE_TEMP", "0") != "0"
    print(f"lanes_decode {{run}}: 50.0 tok/s")
    for i, p in enumerate(run.split(",")):
        salt = (draw if hot else 0) + 5 * (fault == name + (" sampled" if hot else " greedy") and i == 1)
        print(f"lanes_decode ids lane={{i}}:", *((k * 31 + i + 7 * hot + salt) % 1000 for k in range(int(sys.argv[4]))))
if name == "on" and fault != "no log":
    import test_draft_odds as T
    T.log(env["FNX_DRAFT_ODDS"], 1.0, n=400, drawn_ones=fault not in ("the law", "best ones"))
    if fault == "the law":   # called drawn, and they stand as best tokens do
        text = open(env["FNX_DRAFT_ODDS"]).read().replace("\\nw ", "\\nd ")
        open(env["FNX_DRAFT_ODDS"], "w").write(text)
sys.exit(3 if fault == name + " fails" else 0)
'''


def run(tmp_path, fault="", undone=True, before=True):
    tree, out, bench = tmp_path / "tree", tmp_path / "out", tmp_path / "bench"
    for d in (tree / "bin", out, bench / "held"): d.mkdir(parents=True)
    for part in ("serve", "ref"): (tree / part).symlink_to(HERE.parent.parent / part)
    for p in ["ds41_dspark_test", "fnx_run"] + ["ds41_dspark_undone1", "ds41_dspark_undone2"] * undone + ["fnx_run_before"] * before:
        (tree / "bin" / p).write_text(PROGRAM.format(python=sys.executable, here=str(HERE))); (tree / "bin" / p).chmod(0o755)
    (out / "lib.sh").write_text((HERE / "lib.sh").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("FNX_")}
    env.update(OUT=str(out), BENCH=str(bench), MODEL="m", MODELS="/models", CUDA_VISIBLE_DEVICES="0,1,2,3,4,5", FAULT=fault)
    done = subprocess.run(["bash", str(HERE / "drawn.sh")], cwd=tree, env=env, capture_output=True, text=True, timeout=120)
    return done.returncode, (out / "summary.txt").read_text()


def test_all_well(tmp_path):
    rc, said = run(tmp_path)
    assert rc == 0, said
    assert said.count("fails, as it has to") == 2 and "before and off: the same tokens in 12 streams" in said and "off and on: the same tokens in 5 streams" in said and "Does the log fit" in said


def test_a_build_without_the_extras(tmp_path):
    rc, said = run(tmp_path, undone=False, before=False)
    assert rc == 0 and "before" not in said and "undone" not in said, said


@pytest.mark.parametrize("fault, why", [("ds41_dspark_test", "the draw on the card"), ("ds41_dspark_undone2", "undone2 passes"), ("off greedy", "before and off write"), ("off sampled", "before and off write"),
                                        ("on greedy", "off and on write"), ("before fails", "before ended with 3"), ("on fails", "on ended with 3"), ("the switch does nothing", "the switch does nothing"),
                                        ("the law", "do not stand as often"), ("best ones", "no drawn drafts"), ("no log", "the log:")])
def test_each_fault(tmp_path, fault, why):
    rc, said = run(tmp_path, fault)
    assert rc != 0 and why in said and "NOT AS IT SHOULD BE" in said, said
