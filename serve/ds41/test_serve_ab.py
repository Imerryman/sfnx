"""serve_ab.py must not call a run good that has fewer answers than it asked for, or asked for none. Its groups over answers made up here; no server."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve_ab


def answer(name, text="hello"):
    return dict(label=name, request="", n=60, prompt=1200, finish="stop", ttft=.5, first=10., last=11., cached=1000, tps=59., text=text, calls=[],
                timings=dict(prompt_ms=200., predicted_per_second=60.))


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
