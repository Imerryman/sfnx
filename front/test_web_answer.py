"""front/test_web_answer.py - the web page and an answer that ends before it is whole.

The server says `data: [DONE]` behind a whole answer.  A stream that ends without it (the server gone, the line cut, a client taken for gone) is one that broke off, and the page says so.  With node,
the page's own code from the request to the end of the stream.  Skipped without node.

    python -m unittest front.test_web_answer -v
"""
import json
import shutil
import subprocess
import unittest

from front.test_web_sampling import APP, slice_between

STUBS = """
const said = [], m = {role: "assistant", text: "", reasoning: ""}, controller = {signal: null}, body = {}, el = null;
const headers = () => ({}), updateAssistant = () => {}, scrollDown = () => {}, requestAnimationFrame = () => 1, toast = (...x) => said.push(x);
const pieces = PIECES.map((x) => new TextEncoder().encode(x)), fails = FAILS;
const fetch = async () => ({ok: true, status: 200, body: {getReader: () => ({read: async () => {
  if (pieces.length) return {value: pieces.shift(), done: false};
  if (fails) { const e = new Error("gone"); e.name = fails; throw e; }
  return {done: true};
}})}});
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebAnswer(unittest.TestCase):
    def answer(self, *pieces, fails=None):
        code = slice_between(APP.read_text(encoding="utf-8"), "  let firstAt = null", "\n  if (thinkStart && m.thinkSecs == null)")
        js = STUBS.replace("PIECES", json.dumps(pieces)).replace("FAILS", json.dumps(fails)) + "(async () => {" + code + "\nconsole.log(JSON.stringify({m, said}));})();"
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        got = json.loads(out.stdout)
        return got["m"], got["said"]

    @staticmethod
    def word(text):
        return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n"

    def test_a_whole_one(self):
        for pieces in ((self.word("Hel"), self.word("lo"), "data: [DONE]\n\n"), (self.word("Hello") + ": keep-alive\n\ndata: [DO", "NE]\n\n")):
            m, said = self.answer(*pieces)
            self.assertEqual((m["text"], m.get("error"), said), ("Hello", None, []))

    def test_one_that_broke_off(self):
        for pieces in ((self.word("Hel"),), (self.word("Hel"), "data: {\"choi"), ()):
            m, said = self.answer(*pieces)
            self.assertEqual(m["text"], "Hel" if pieces else "")
            self.assertEqual(m["error"], "The answer broke off: the connection ended before it was complete.")
            self.assertEqual([x[:3] for x in said], [["error", "The request failed", m["error"]]])

    def test_the_server_says_why(self):
        m, _ = self.answer(self.word("Hel"), "data: " + json.dumps({"error": {"message": "the engine is gone"}}) + "\n\n")
        self.assertEqual((m["text"], m["error"]), ("Hel", "the engine is gone"))

    def test_the_users_own_stop_is_none(self):
        m, said = self.answer(self.word("Hel"), fails="AbortError")
        self.assertEqual((m["text"], m.get("error"), m["stopped"], said), ("Hel", None, True, []))


if __name__ == "__main__":
    unittest.main()
