"""serve_ab.py must not call a run good that has fewer answers than it asked for, or asked for none. Its groups over answers made up here, and one request at a time
over a stream that is cut off; no engine."""
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve_ab


def answer(name, text="hello"):
    return dict(label=name, request="", n=60, prompt=1200, finish="stop", ttft=.5, first=10., last=11., cached=1000, tps=59., text=text, calls=[],
                timings=dict(prompt_ms=200., predicted_per_second=60.))


class Names(unittest.TestCase):
    def test_a_run_goes_by_its_file(self):
        for path, name in (("/m/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf", "deepseek-v4.1-flash-1214-ud-q4_k_xl"),   # (what it was called before)
                           ("/m/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf", "deepseek-v4.1-flash-1214-ud-q2_k_xl"),
                           ("model.gguf", "model"), ("none", "deepseek-v4.1-flash-1214-ud-q4_k_xl"), (None, "deepseek-v4.1-flash-1214-ud-q4_k_xl")):
            self.assertEqual(serve_ab.name_of(path), name)


class Results(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        (self.dir / "t.engine.log").write_text("")
        for name, value in (("out", self.dir), ("bench", self.dir), ("label", "t")):
            self.put(name, value)

    def put(self, name, value):
        p = mock.patch.object(serve_ab, name, value)
        p.start()
        self.addCleanup(p.stop)

    def asked(self, reply):   # in ask()'s place: reply(name, leave) is its row, None: its thread died before it had one
        def ask(name, req, sink, gate=None, leave=None):
            if gate: gate.wait()
            if row := reply(name, leave): sink.append(row)
        self.put("ask", ask)

    def test_a_stream_that_ends_too_early(self):
        def event(delta, finish=None, **more): return b"data: " + json.dumps(dict(choices=[dict(delta=delta, finish_reason=finish)], **more)).encode() + b"\n\n"
        said = event(dict(content="[DONE] ")) + event(dict(content="is a word"))
        end = event({}, "stop", usage=dict(completion_tokens=2, prompt_tokens=9, prompt_tokens_details=dict(cached_tokens=4)))
        class Handler(http.server.BaseHTTPRequestHandler):
            answer = b""
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(self.answer)
            def log_message(self, *a): pass
        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.put("port", server.server_port)
        for parts, error in ((said + end + b"data: [DONE]\n\n", None), (said + end, "ended before its [DONE]"), (said, "ended before its [DONE]"), (b"", "ended before its [DONE]")):
            Handler.answer, rows = parts, []
            serve_ab.ask("one", serve_ab.body("x", 5), rows)
            (row,) = rows
            if error: self.assertIn(error, row["error"])
            else: self.assertEqual((row.get("error"), row["text"], row["n"], row["cached"]), (None, "[DONE] is a word", 2, 4))

    def test_a_group(self):
        sets = [[("one", {}), ("two", {})], [("three", {})]]
        for two, good in ((answer("two"), True), (dict(label="two", error="HTTP 500"), False), (None, False)):
            self.asked(lambda name, leave: two if name == "two" else answer(name))
            self.assertEqual(serve_ab.group("g", sets), good, two)
        for nothing in ([], [[]], [[], []]):   # an empty pair-requests.json
            self.assertFalse(serve_ab.group("g", nothing))

    def test_agents(self):
        class Agent:
            name, last = "a", 99
            def turn(self, sink):
                if len(sink) == self.last: raise SystemExit   # (its thread ends)
                sink.append(answer(f"a{len(sink)}"))
        self.assertTrue(serve_ab.agents("agent1", [Agent()], 3))
        self.assertFalse(serve_ab.agents("agent1", [Agent()], 0))
        Agent.last = 2
        self.assertFalse(serve_ab.agents("agent1", [Agent()], 3))

    def test_no_turns_are_refused_before_a_load(self):
        (self.dir / "agent").mkdir()
        (self.dir / "agent/a.json").write_text("{}")
        with mock.patch.dict(os.environ, AGENT_TURNS="0"), self.assertRaisesRegex(SystemExit, "a turn at least"):
            serve_ab.main("t", ["agent1"])

    def test_a_long_read_that_was_dropped(self):
        (self.dir / "long").mkdir()
        (self.dir / "long/l_64k.json").write_text(json.dumps(dict(text="x", codes=dict(Elm=["111", 0], Oak=["222", 0]))))
        def rows(short, again="111 and 222"):
            return lambda name, leave: dict(label=name, error="hung up") if leave else short if name.startswith("the short") else answer(name, again if "again" in name else "111")
        self.asked(rows(answer("the short one behind it")))
        self.assertTrue(serve_ab.cancel())
        self.asked(rows(answer("the short one behind it"), "111"))
        self.assertFalse(serve_ab.cancel())
        self.asked(rows(dict(label="the short one behind it", error="timed out")))
        self.assertFalse(serve_ab.cancel())

    def test_a_group_needs_its_own_files_only(self):
        self.assertEqual(serve_ab.texts(["fan"]), ([], []))   # (none of them is there)
        (self.dir / "pair-requests.json").write_text('[{"messages": []}]')
        self.assertEqual(serve_ab.texts(["fan", "serial"]), ([("code00", {"messages": []})], []))


if __name__ == "__main__":
    unittest.main()
