"""SERVED=1 gives a lab the settings of serve/sfnx-ds41-8card.json (lib.sh, served): all of them but the model's files, and none that only labs have. What is new in the profile reaches the labs by itself."""
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PROFILE = json.loads((ROOT / "serve/sfnx-ds41-8card.json").read_text())["env"]
FILES = {"FNX_DS41_ENGRAM", "FNX_DSPARK", "FNX_EXPERT_ROUTES"}
SCRIPT = """source "$LIB"; fast_engine; fast_load; export FNX_GRAPH_SLOTS=4 FNX_STAGE_SLOTS=2 FNX_DS41_POOL_POSITIONS=393216 FNX_DS41_ADAPT_BACKED=384; served; env -0 > "$OUT/env" """


def settings(out, prefix=ROOT, **given):
    r = subprocess.run(["bash", "-c", SCRIPT], env={"PATH": os.environ["PATH"], "OUT": str(out), "LIB": str(HERE / "lib.sh"), "PREFIX": str(prefix), **given}, capture_output=True, text=True)
    there = out / "env"
    return r, dict(x.split("=", 1) for x in there.read_text().split("\0") if x) if there.exists() else None


def test_a_lab_has_what_is_served(tmp_path):
    r, has = settings(tmp_path, SERVED="1")
    assert r.returncode == 0, r.stderr
    assert {k for k, v in PROFILE.items() if "/" in v} == FILES and not FILES & has.keys()
    for k, v in PROFILE.items():
        if k not in FILES | {"FNX_DS41_READ_LINE"}:
            assert has[k] == v, k
    assert has["FNX_DS41_READ_LINE"] == "0" and has["FNX_DS41_ADAPT_BACKED"] == "384"        # (what the profile does not have stays as it was given)
    assert not {"FNX_CPU_POOL_MIX", "FNX_GRAPH_SLOTS", "FNX_STAGE_SLOTS"} & has.keys()
    assert f"settings: {len(PROFILE) - len(FILES)}," in r.stdout


def test_without_it_a_lab_is_what_it_was(tmp_path):
    r, has = settings(tmp_path)
    assert r.returncode == 0 and not r.stdout, r.stdout
    assert (has["FNX_DS41_RING"], has["FNX_DS41_POOL_POSITIONS"], has["FNX_CPU_POOL_MIX"], has["FNX_GRAPH_SLOTS"]) == ("1", "393216", "2", "4") and "FNX_DS41_WINDOW_FAST" not in has


def test_no_profile_no_lab(tmp_path):
    r, has = settings(tmp_path, prefix=tmp_path, SERVED="1")
    assert r.returncode == 9 and has is None and "not there" in r.stdout
