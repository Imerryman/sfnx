"""The stand-in for a card's test program refuses what the program itself would refuse, so that a rehearsal shows it and not the cards."""
import os, pathlib, shutil, subprocess

HERE = pathlib.Path(__file__).resolve().parent


def ask(tmp, name, *args):
    tree = tmp / "tree"
    if not tree.exists():
        (tree / "bin").mkdir(parents=True)
        for d in ("tools", "src", "front", "serve"): (tree / d).symlink_to(HERE.parent.parent / d)
    program = tree / "bin" / name
    shutil.copy(HERE / "stand_in.py", program)
    program.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FNX_")}
    return subprocess.run([str(program), *args], env=env, capture_output=True, text=True, timeout=60)


def test_an_argument_that_needs_another(tmp_path):
    alone = ask(tmp_path, "ds41_dspark_test", "--cards", "0,1,2,3", "--replay", "-")
    assert alone.returncode == 97 and "--replay needs --models" in alone.stderr
    whole = ask(tmp_path, "ds41_dspark_test", "--cards", "0,1,2,3", "--models", "/models", "--replay", "-")
    assert whole.returncode == 0 and "0 failed" in whole.stdout


def test_an_argument_that_there_is_not(tmp_path):
    said = ask(tmp_path, "ds41_dspark_test", "--card", "0,1")
    assert said.returncode == 97 and "no such argument: --card" in said.stderr


def test_every_line_of_the_card_tests_is_taken(tmp_path):
    lines = [l.split("#")[0].split() for l in (HERE / "card_tests.sh").read_text().splitlines() if l.startswith(("one ", "stage "))]
    assert len(lines) > 20
    for _, name, program, *args in lines:
        said = ask(tmp_path, pathlib.Path(program).name, *(a.strip('"').replace("$MODELS", "/models") for a in args))
        assert said.returncode == 0, (name, said.stderr)
