"""CPU-only unit tests for tools/cardwait/score.py; synthetic inputs, no network."""

import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import score  # noqa: E402

FIXTURES = HERE / "fixtures"


def close(a, b, eps=1e-9):
    assert a is not None and b is not None, (a, b)
    assert math.isclose(a, b, rel_tol=0, abs_tol=eps), (a, b)


def write(tmp, name, text):
    p = Path(tmp) / name
    p.write_text(text)
    return str(p)


BUSY_LOG = """\
[sfnx] 2026-01-01 00:00:00 engine started: /bin/sfnx --serve
sfnx busy 100.000 to 102.000 s: stage 0 compute 50% wait-cpu 0% draft 0% wait-other-stage 10% idle 40%; stage 1 compute 40% wait-cpu 2% draft 8% wait-other-stage 15% idle 35%; cpu pool busy 5% of 2000 ms; windows 20, a pass 8.0 and 9.0 ms; 2 drains
sfnx busy 102.000 to 103.000 s: stage 0 compute 20% wait-cpu 0% draft 0% wait-other-stage 0% idle 80%; stage 1 compute 10% wait-cpu 1% draft 0% wait-other-stage 5% idle 84%; cpu pool busy 1% of 1000 ms; windows 10, a pass 9.0 and 10.0 ms; 1 drains
sfnx busy 103.000 to 103.500 s: stage 0 compute 99% wait-cpu 0% draft 0% wait-other-stage 0% idle 1%; stage 1 compute 0% wait-cpu 0% draft 0% wait-other-stage 0% idle 100%; cpu pool busy 0% of 500 ms; windows 5, a pass 1.0 and 1.0 ms; 0 drains
[sfnx] 2026-01-01 01:00:00 engine started: /bin/sfnx --serve
sfnx busy 200.000 to 204.000 s: stage 0 compute 10% wait-cpu 0% draft 0% wait-other-stage 5% idle 85%; stage 1 compute 20% wait-cpu 1% draft 5% wait-other-stage 10% idle 64%; cpu pool busy 2% of 4000 ms; windows 16, a pass 8.0 and 10.0 ms; 3 drains
"""


def test_busy_parser_sessions_weights_and_buckets():
    with tempfile.TemporaryDirectory() as tmp:
        path = write(tmp, "engine.log", BUSY_LOG)
        res = score.busy_analysis([path])
    assert len(res["sessions"]) == 2
    s1, s2 = res["sessions"]
    assert s1["ts"] == "2026-01-01 00:00:00"
    assert s1["n_lines"] == 2 and s1["skipped_short"] == 1
    close(s1["covered_s"], 3.0)
    close(s1["stage0"]["shares_time_weighted_pct"]["compute"], 40.0)
    close(s1["stage0"]["shares_time_weighted_pct"]["wait_other"], 20.0 / 3.0)
    close(s1["stage1"]["shares_time_weighted_pct"]["compute"], 30.0)
    close(s1["stage1"]["shares_time_weighted_pct"]["draft"], 16.0 / 3.0)
    close(s1["pool_busy_pct_time_weighted"], 11.0 / 3.0)
    assert s1["windows"]["count"] == 30
    close(s1["windows"]["per_s"], 10.0)
    close(s1["stage0"]["pass_ms"]["mean_window_weighted"], (20 * 8.0 + 10 * 9.0) / 30.0)
    close(s1["stage0"]["wait_other_abs_s"]["p50"], 0.2)
    close(s1["stage0"]["wait_other_abs_s"]["p90"], 0.2)
    assert s1["drains"]["total"] == 3
    b = s1["load_buckets"]["8-16"]
    assert b["n_lines"] == 2 and b["windows"] == 30
    close(b["covered_pct"], 100.0)
    close(b["stage1_shares_pct"]["draft"], 16.0 / 3.0)
    # percentile definition: sorted[min(n-1, floor(q*n))]
    assert s1["stage0"]["per_line_pct"]["compute"]["p50"] == 50.0
    assert s1["stage0"]["per_line_pct"]["compute"]["p90"] == 50.0
    assert s1["stage0"]["per_line_pct"]["compute"]["max"] == 50.0

    assert s2["n_lines"] == 1 and s2["covered_s"] == 4.0
    assert s2["load_buckets"]["4-8"]["n_lines"] == 1
    total = res["total"]
    assert total["n_lines"] == 3 and total["n_sessions"] == 2
    close(total["covered_s"], 7.0)
    close(total["stage0"]["shares_time_weighted_pct"]["compute"], 160.0 / 7.0)
    close(total["windows"]["per_s"], 46.0 / 7.0)
    assert total["skipped_short"] == 1


LINES_LOG = """\
sfnx line: 10.500 s: a window 11 ms after the last (waited 100, let in 10, booked 2), its own time 20 ms, the reads held back; 3 on their way
sfnx line: 11.000 s: a window 0 ms after the last (waited 0, let in 0, booked 0), its own time 30 ms; 1 on their way
"""


def test_lines_parser():
    with tempfile.TemporaryDirectory() as tmp:
        path = write(tmp, "engine.log", LINES_LOG)
        res = score.lines_analysis([path])
    assert res["n"] == 2 and res["held_back_count"] == 1
    close(res["waited_ms"]["mean"], 50.0)
    assert res["waited_ms"]["p50"] == 100.0  # floor(0.5*2) -> index 1
    assert res["waited_ms"]["max"] == 100.0
    assert res["let_in_ms"]["p50"] == 10.0
    assert res["booked_ms"]["max"] == 2.0
    assert res["own_ms"]["p50"] == 30.0
    assert res["after_ms"]["max"] == 11.0


def test_slots_parser():
    log = """\
sfnx: slot 0 (lane 3) admitted: prompt 100 = 20 reused + 80 read in 120 ms; 2 slots decoding
sfnx: slot 0 done: 50 tokens in 250 ms (stop), 0 slots decoding, drafts 4 of 5; graph captures so far 1 solo, 2 batched, 3 draft, 400 ms
sfnx: slot 1 done: 10 tokens in 100 ms (cancel), 0 slots decoding; graph captures so far 2 solo, 3 batched, 4 draft, 500 ms
"""
    with tempfile.TemporaryDirectory() as tmp:
        path = write(tmp, "engine.log", log)
        res = score.slots_analysis([path])
    a, d = res["admitted"], res["done"]
    assert a["n"] == 1
    assert a["read_tok"]["max"] == 80
    close(a["read_ms"]["mean"], 120.0)
    assert d["n"] == 2
    assert d["finish_reasons"] == {"stop": 1, "cancel": 1}
    close(d["tokens"]["mean"], 30.0)
    close(d["ms"]["max"], 250.0)
    gc = d["graph_captures"]
    assert gc["solo"] == {"last": 2, "max": 2}
    assert gc["batched"] == {"last": 3, "max": 3}
    assert gc["draft"] == {"last": 4, "max": 4}
    assert gc["ms"] == {"last": 500.0, "max": 500.0}


def test_requests_parser():
    data = {
        "requests": [
            {
                "duration_s": 10.0,
                "finish": "stop",
                "first_engine_token_s": 1.0,
                "prompt_ms": 500.0,
                "decode_ms": 900.0,
                "prompt_tokens": 100,
                "reused": 80,
                "output_tokens": 5,
                "decode_tok_s": 10.0,
            },
            {
                "duration_s": 20.0,
                "finish": "stop",
                "first_engine_token_s": 2.0,
                "prompt_ms": 1000.0,
                "decode_ms": 1800.0,
                "prompt_tokens": 50,
                "reused": 0,
                "output_tokens": 15,
                "decode_tok_s": 20.0,
            },
            {
                "duration_s": 30.0,
                "finish": "cancel",
                "first_engine_token_s": 5.0,
                "prompt_ms": 2000.0,
                "decode_ms": None,
                "prompt_tokens": 10,
                "reused": 5,
                "output_tokens": 7,
                "decode_tok_s": None,
            },
        ]
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = write(tmp, "metrics.json", json.dumps(data))
        res = score.requests_analysis(path)
    assert res["requests"] == 3
    assert res["finish_reasons"] == {"stop": 2, "cancel": 1}
    m = res["metrics"]
    close(m["admission_wait_s"]["mean"], 1.5)
    assert m["admission_wait_s"]["p50"] == 1.0
    assert m["admission_wait_s"]["p90"] == 3.0
    assert m["admission_wait_s"]["max"] == 3.0
    assert m["prompt_ms"]["p50"] == 1000.0
    assert m["prompt_ms"]["p90"] == 2000.0
    close(m["new_tokens"]["mean"], (20 + 50 + 5) / 3.0)
    assert m["decode_tok_s"]["n"] == 2
    assert m["decode_tok_s"]["max"] == 20.0
    # also accepts a bare JSON list
    with tempfile.TemporaryDirectory() as tmp:
        path = write(tmp, "metrics.json", json.dumps(data["requests"]))
        assert score.requests_analysis(path)["requests"] == 3


TRACE_CSV = """\
device,start_ns,end_ns,graph_node:stream,name,extra
0,0,2000000,0:1,fnx::k_compute_a,1x1
0,2000000,3000000,0:1,[memcpy 1],1x1
0,3000000,4000000,0:1,fnx::k_pipe_wait,1x1
0,5000000,6000000,0:1,fnx::k_compute_a,1x1
1,1000000,3000000,0:2,fnx::k_compute_b,1x1
1,6000000,7000000,0:2,fnx::k_pipe_wait,1x1
1,7000000,8000000,0:2,fnx::k_compute_b,1x1
"""


def test_trace_parser_cards_stages_and_gaps():
    with tempfile.TemporaryDirectory() as tmp:
        path = write(tmp, "trace.csv", TRACE_CSV)
        res = score.trace_analysis(path, top_kernels=5)
        res2 = score.trace_analysis(path, start_s=0.001, end_s=0.005)
    close(res["wall_s"], 0.008)
    assert res["rows"] == 7 and res["devices"] == [0, 1]
    c0, c1 = res["cards"]["0"], res["cards"]["1"]
    close(c0["pure_compute_pct"], 37.5)
    close(c0["copy_memset_pct"], 12.5)
    close(c0["wait_spin_pct"], 12.5)
    close(c0["idle_pct"], 37.5)
    close(c1["pure_compute_pct"], 37.5)
    close(c1["copy_memset_pct"], 0.0)
    close(c1["wait_spin_pct"], 12.5)
    close(c1["idle_pct"], 50.0)
    st = res["stages"]
    assert st["stage0_devices"] == [0] and st["stage1_devices"] == [1]
    close(st["both_active_pct"], 25.0)
    close(st["stage0_only_pct"], 25.0)
    close(st["stage1_only_pct"], 12.5)
    close(st["neither_pct"], 37.5)
    gaps = res["gaps"]
    close(gaps["total_gap_ms"], 4.0)
    b = gaps["buckets"]["<5ms"]
    assert b["count"] == 2
    close(b["gap_ms"], 4.0)
    close(b["gap_pct"], 100.0)
    top = gaps["top_kernels_by_gap_after"]
    assert top[0]["kernel"] == "fnx::k_compute_b"
    close(top[0]["gap_ms"], 3.0)
    assert top[1]["kernel"] == "fnx::k_pipe_wait"
    close(top[1]["gap_ms"], 1.0)
    # explicit window
    close(res2["wall_s"], 0.004)


def test_compare_golden():
    baseline = FIXTURES / "baseline.json"
    candidate = FIXTURES / "candidate.json"
    expected = (FIXTURES / "expected_compare.txt").read_text()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = score.main(["compare", str(baseline), str(candidate)])
    assert rc == 0
    assert out.getvalue() == expected


def test_compare_labels():
    baseline = FIXTURES / "baseline.json"
    candidate = FIXTURES / "candidate.json"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = score.main(
            ["compare", str(baseline), str(candidate), "--labels", "base", "cand"]
        )
    assert rc == 0
    assert out.getvalue().startswith("Metric | base | cand | delta | delta %\n")


def test_all_writes_scorecard_json_and_md():
    with tempfile.TemporaryDirectory() as tmp:
        write(tmp, "engine.log", BUSY_LOG + LINES_LOG)
        write(
            tmp,
            "metrics.json",
            json.dumps(
                {
                    "requests": [
                        {
                            "duration_s": 10.0,
                            "finish": "stop",
                            "first_engine_token_s": 1.0,
                            "prompt_ms": 500.0,
                            "decode_ms": 900.0,
                            "prompt_tokens": 100,
                            "reused": 80,
                            "output_tokens": 5,
                            "decode_tok_s": 10.0,
                        }
                    ]
                }
            ),
        )
        write(tmp, "trace.csv", TRACE_CSV)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = score.main(["all", tmp, "--out", tmp])
        assert rc == 0
        card = json.loads((Path(tmp) / "scorecard.json").read_text())
        md = (Path(tmp) / "scorecard.md").read_text()
    assert card["busy"]["total"]["n_lines"] == 3
    assert card["lines"]["n"] == 2
    assert card["slots"]["admitted"]["n"] == 0
    assert card["requests"]["requests"] == 1
    assert card["trace"]["rows"] == 7
    assert "# sfNX card-wait scorecard" in md
    assert "Requests" in md
