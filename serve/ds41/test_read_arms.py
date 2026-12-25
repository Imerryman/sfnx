"""python3 -m pytest -q serve/ds41/test_read_arms.py"""
import read_arms


def log(tmp_path, sizes, arms, kl="0e+00", n=8, digits=0):
    """A lab's lines: each size's time in ms for the first arm and what the others take of it"""
    text = ["turns /bench/turns/a.bin: 118000 tokens read in 44.0 s"]
    for t, (rows, base) in enumerate(sizes.items(), 1):
        mine = [[base * a[rows] * (1 + .002 * (i % 3)) for i in range(n)] for a in arms]
        text.append(f"turns {t}: {rows} rows at 118000, ms: " + " | ".join(" ".join(f"{x:.{digits}f}" for x in m) for m in mine) + "; KL: " + " ".join([kl] * len(arms)))
    path = tmp_path / "reads.log"
    path.write_text("\n".join(text) + "\nturns arm 0 -: 100 rows a read\n")
    return str(path)


LONG = {1100: 10350, 1500: 12000, 2000: 14000, 3000: 19000, 4000: 24000}
SHORT = {48: 20000, 96: 25000, 190: 31000, 240: 35000, 512: 60000, 960: 90000}


def run(monkeypatch, capsys, rule, path):
    monkeypatch.setattr("sys.argv", ["read_arms.py", rule, path])
    return read_arms.main(), capsys.readouterr().out


def test_r10(tmp_path, monkeypatch, capsys):
    one = dict.fromkeys(LONG, 1.0)
    for less, code in ((dict.fromkeys(LONG, .95), 0), (dict.fromkeys(LONG, .975), 1), ({**dict.fromkeys(LONG, .93), 4000: 1.02}, 1), ({**dict.fromkeys(LONG, .95), 4000: 1.005}, 0)):
        rc, said = run(monkeypatch, capsys, "r10", log(tmp_path, LONG, (one, less), kl="3e-04"))
        assert (rc, "r10: " + ("PASSED" if not code else "NOT PASSED") in said) == (code, True), said


def test_r17(tmp_path, monkeypatch, capsys):
    one = dict.fromkeys(SHORT, 1.0)
    for once, mine, kl, code in ((.98, .97, "0e+00", 0), (.98, .985, "0e+00", 1), (.972, .97, "0e+00", 1), (.98, .97, "1e-09", 1), (1.0, .99, "0e+00", 1)):
        rc, said = run(monkeypatch, capsys, "r17", log(tmp_path, SHORT, (one, dict.fromkeys(SHORT, once), dict.fromkeys(SHORT, mine)), kl))
        assert rc == code, said


def test_r05(tmp_path, monkeypatch, capsys):
    six = {512: 6000, 768: 8000, 1024: 9200, 1536: 12000, 2048: 14000, 3072: 19000}
    for all_of_it, code in ((.99, 0), (1.015, 0), (1.03, 1)):
        rc, said = run(monkeypatch, capsys, "r05", log(tmp_path, six, (dict.fromkeys(six, 1.0), dict.fromkeys(six, all_of_it)), kl="2e-03", n=6))
        assert rc == code, said


def test_list(tmp_path, monkeypatch, capsys):   # R17's second limit, measured once more: the sum of the medians decides alone
    ms = {48: 165, 96: 225.5, 190: 310.5, 240: 347, 512: 531.5, 960: 789.5}   # (0.40% of them together is 9.5 ms)
    one = dict.fromkeys(ms, 1.0)
    for mine, kl, n, code in ((dict.fromkeys(ms, .9955), "0e+00", 40, 0), (dict.fromkeys(ms, .9965), "0e+00", 40, 1), (dict.fromkeys(ms, .998), "0e+00", 152, 1), (dict.fromkeys(ms, .99), "1e-09", 40, 1),
                              ({**one, 960: .985}, "0e+00", 40, 0), ({**dict.fromkeys(ms, .99), 960: 1.005}, "0e+00", 40, 0), (dict.fromkeys(ms, .99), "0e+00", 39, 3)):
        rc, said = run(monkeypatch, capsys, "list", log(tmp_path, ms, (one, mine), kl, n, digits=2))
        assert rc == code, said


def test_nothing_to_judge(tmp_path, monkeypatch, capsys):
    one = dict.fromkeys(LONG, 1.0)
    assert run(monkeypatch, capsys, "r10", log(tmp_path, {1100: 10350}, (one, one)))[0] == 3      # a size only
    assert run(monkeypatch, capsys, "r10", log(tmp_path, LONG, (one, one, one)))[0] == 3          # an arm too many
    assert run(monkeypatch, capsys, "r10", log(tmp_path, LONG, (one, one), n=3))[0] == 3
