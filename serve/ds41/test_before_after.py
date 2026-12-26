import pathlib
import subprocess
import sys

TOOL = pathlib.Path(__file__).with_name("before_after.py")
HEAD = "lanes_decode {name} ({n} lanes): prompts read in 0.1 s; every lane in: 40.0 tok/s, 6.0 rows and 30.00 ms a window (9 windows)"


def log(tmp_path, name, runs):
    """runs: (settings, prompts, tokens by lane, bits by lane)"""
    text = []
    for sets, prompts, ids, bits in runs:
        text += [f"lanes_decode set {k}={v}" for k, v in sets.items()]
        text += [f"lanes_decode bits lane={lane}: {b}" for lane, b in enumerate(bits)]
        text += [HEAD.format(name=prompts, n=len(ids)), f"lanes_decode {prompts} ({len(ids)} lanes): 3 graphs captured"]
        text += [f"lanes_decode ids lane={lane}: {i}" for lane, i in enumerate(ids)]
    path = tmp_path / name
    path.write_text("\n".join(text) + "\n")
    return path


def held(a, b):
    r = subprocess.run([sys.executable, TOOL, a, b], capture_output=True, text=True)
    return r.returncode, r.stdout


MOVE, STAY = {"FNX_DS41_ADAPT": "1"}, {"FNX_DS41_ADAPT": "0"}
BASE = [(MOVE, "/b/x.bin", ["1 2 3"], ["aa"]), (STAY, "/b/x.bin", ["1 2 3"], ["aa"]), ({}, "/b/x.bin,/b/y.bin", ["1 2 3", "4 5"], ["aa", "bb"])]


def test_the_same_runs(tmp_path):
    rc, out = held(log(tmp_path, "a", BASE), log(tmp_path, "b", BASE))
    assert rc == 0 and "the same: 11 tokens, 4 reads to the last bit; 0 differ" in out


def test_another_token_and_a_shorter_answer(tmp_path):
    other = [BASE[0], (STAY, "/b/x.bin", ["1 9 3"], ["aa"]), ({}, "/b/x.bin,/b/y.bin", ["1 2 3", "4"], ["aa", "bb"])]
    rc, out = held(log(tmp_path, "a", BASE), log(tmp_path, "b", other))
    assert rc == 1 and "x, staying, stream 0: other tokens from 1 of 3" in out and "x+y, staying, stream 1: other tokens from 1 of 2" in out


def test_other_bits_under_the_same_tokens(tmp_path):
    other = [BASE[0], (STAY, "/b/x.bin", ["1 2 3"], ["ab"]), BASE[2]]
    rc, out = held(log(tmp_path, "a", BASE), log(tmp_path, "b", other))
    assert rc == 1 and "its read left other bits" in out and "1 differ" in out


def test_moving_is_not_held_to_staying(tmp_path):
    rc, out = held(log(tmp_path, "a", BASE[1:]), log(tmp_path, "b", BASE))
    assert rc == 0 and "x, moving: not in the first log" in out


def test_a_labs_stand_ins_are_left_out(tmp_path):
    lab = [BASE[0], BASE[1], ({"FNX_DS41_CEILING": "all"}, "/b/x.bin", ["7 7 7"], ["cc"]), ({"FNX_DS41_CEILING": "off"}, "/b/x.bin,/b/y.bin", ["1 2 3", "4 5"], ["aa", "bb"])]
    rc, out = held(log(tmp_path, "a", lab), log(tmp_path, "b", BASE))
    assert rc == 0 and "the same: 11 tokens" in out


def test_nothing_to_compare(tmp_path):
    assert held(log(tmp_path, "a", BASE), log(tmp_path, "b", []))[0] == 1
    rc, out = held(log(tmp_path, "a", BASE), log(tmp_path, "b", [(STAY, "/b/x.bin", [""], ["aa"])]))
    assert rc == 1 and "a stream without a token" in out


LOAD = """ds41 DSpark plan: CUDA 0, taps CUDA 4, weights 9378217216 B
ds41 budget: card 0 VRAM (device 0, node 0): weights 1980 + 3855 resident experts 18239 = 21183 MiB of usable 21449; free now {free} of 32494 MiB
ds41 card 0: 2 groups, 608 FF, {hot} hot + 0 copy slots, scratch 0 MiB left
ds41 card 0: 2 groups, 608 FF, 1 hot + 0 copy slots, scratch 0 MiB left
"""


def test_the_plans(tmp_path):
    a, b = log(tmp_path, "a.log", BASE), log(tmp_path, "b.log", BASE)
    rc, out = held(a, b)
    assert rc == 0 and "the plans are not compared" in out
    (tmp_path / "a.err").write_text(LOAD.format(free=10598, hot=3855))
    (tmp_path / "b.err").write_text(LOAD.format(free=9000, hot=3855))   # (what is free besides is not the plan's)
    rc, out = held(a, b)
    assert rc == 0 and "the plans: 3 lines the same, 0 differ" in out
    (tmp_path / "b.err").write_text(LOAD.format(free=9000, hot=3854))
    rc, out = held(a, b)
    assert rc == 1 and "ds41 card 0: 2 groups, 608 FF, 3855 hot + 0 copy slots before, 2 groups, 608 FF, 3854 hot + 0 copy slots after" in out
