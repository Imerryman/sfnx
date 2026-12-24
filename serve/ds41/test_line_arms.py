"""python3 -m pytest -q serve/ds41/test_line_arms.py"""
import line_arms


def rows(long=(100.0, 100.4), short=(90.0, 90.6), on_long=(96.0, 96.4), on_short=(90.3, 90.1), silence=450.0, words=(4000, 4100, 3900)):
    out = []
    for name, times in (("off", (long, short)), ("on", (on_long, on_short))):
        for kind, sizes, both in zip(("long", "short"), ((1100, 1500, 2000), (96, 200, 600)), times):
            for s in both:
                out.append(dict(phase=name, part=kind, s=s, words=list(words), silence_ms=silence if name == "on" else 220.0, reads={str(n): [n * .6, n * .7] for n in sizes}))
    return out


def test_the_cards_limits():
    assert line_arms.judge(rows())[1] is True
    assert line_arms.judge(rows(on_long=(97.6, 97.4)))[1] is False            # 2.7% sooner
    assert line_arms.judge(rows(on_short=(91.4, 91.6)))[1] is False           # the shorter ones later than two phases of one setting are apart
    assert line_arms.judge(rows(silence=601.0))[1] is False
    assert any(x.startswith("NOT ") and "longest silence" in x for x in line_arms.judge(rows(silence=601.0))[0])


def test_no_harm_beside_others():
    assert line_arms.judge(rows(on_long=(100.5, 100.7), on_short=(90.9, 90.7)), rule="mixed")[1] is True
    assert line_arms.judge(rows(on_long=(103.0, 103.4), on_short=(90.9, 90.7)), rule="mixed")[1] is False
    assert line_arms.judge(rows(silence=700.0), rule="mixed")[1] is True and line_arms.judge(rows(silence=1001.0), rule="mixed")[1] is False


def test_what_the_line_says(tmp_path, monkeypatch, capsys):
    import json
    path = tmp_path / "phases.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows()))
    for args, last, code in (([], "on (r15): PASSED", 0), (["on"], "on (r15): PASSED", 0), (["on", "mixed"], "on (mixed): PASSED", 0), (["all"], "all (r15): NOTHING TO JUDGE", 3)):
        monkeypatch.setattr("sys.argv", ["line_arms.py", str(path), *args])
        assert line_arms.main() == code
        assert capsys.readouterr().out.strip().splitlines()[-1] == last


def test_r05():
    def wide(less, silence=700.0, off=600.0):
        out = []
        for name, by in (("off", 1.0), ("loads", less)):
            for k in (1.0, 1.01):
                out.append(dict(phase=name, part="wide", s=100 * by * k, words=[1, 2, 3], silence_ms=off if name == "off" else silence, reads={str(n): [n * k * by, n * k * (by if name == "off" else by * .99)] for n in (512, 768, 1024)}))
        return out
    assert line_arms.judge(wide(.975), "loads", "r05")[1] is True
    assert line_arms.judge(wide(.99), "loads", "r05")[1] is False
    assert line_arms.judge(wide(.95, silence=1001.0), "loads", "r05")[1] is False
    assert line_arms.judge(wide(.95, silence=1001.0, off=1050.0), "loads", "r05")[1] is True      # (it was as long before)
    assert line_arms.judge(rows(), "on", "r05")[1] is None


def test_nothing_to_judge():
    r = rows()
    assert line_arms.judge(r[:-1])[1] is None                                 # one phase only
    assert line_arms.judge(r, "all")[1] is None
    r[-1]["words"] = [1, 2, 3]
    assert line_arms.judge(r)[1] is None                                      # other work
    r = rows()
    r[0]["reads"]["1100"].append(5.0)
    assert line_arms.judge(r)[1] is None


def test_silences():
    import line_lab
    at = [0.0, 0.1, 0.9, 1.0, 3.0, 3.1]
    assert abs(line_lab.silences(at, [(0.5, 1.2)]) - 2.0) < 1e-9              # (1.0 to 3.0 begins within the read)
    assert abs(line_lab.silences(at, [(0.2, 0.8)]) - 0.8) < 1e-9
    assert line_lab.silences(at, [(5.0, 6.0)]) == 0.0
