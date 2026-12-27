"""CPU fixtures for the card gate's writer timing and picture concurrency."""

from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

front = ModuleType("front.server")
front.load_tokenizer = None
with patch.dict(sys.modules, {"front.server": front}):
    import panel


class WordTokenizer:
    def encode(self, text, parse_special=False):
        return text.split()


class CardPanelTest(unittest.TestCase):
    def test_worker_exit_reports_sigill_from_direct_and_wrapped_worker(self):
        self.assertEqual(panel.worker_exit(-signal.SIGILL), "SIGILL")
        self.assertEqual(panel.worker_exit(128 + signal.SIGILL), "SIGILL")
        self.assertFalse(panel.worker_ready(b"ERR vision failed\n"))
        self.assertTrue(panel.worker_ready(b"READY 5120\n"))

    def test_writer_floor_only_applies_until_header(self):
        picture = panel.Reply(10, 12, 15, [(14, "74")])
        for label, rate, gap, wanted in (
            ("slow reading", 10, False, True),
            ("slow encoding", 6, False, False),
            ("pause across header", 10, True, False),
        ):
            with self.subTest(label=label), patch.object(panel, "report") as report:
                chunks = [(9.9, "WRITER-0\n")]
                chunks += [(10 + i / 10, " word" * rate) for i in range(20 - 2 * gap)]
                chunks += [(12.2 + i / 4, " word" * 4) for i in range(9)]
                writer = panel.Reply(9, 9.5, 15, chunks)
                self.assertEqual(panel.writer_check("exact", 7, 0, writer, picture, WordTokenizer(), 100), wanted)
                self.assertIn("read_tok_s=16.0", report.call_args.args[0])

    def test_four_writers_get_room_to_span_the_request(self):
        def stream(parts, tokens, first=None, **kw):
            if first is not None:
                self.assertEqual(tokens, 4096)
                first.set()
            return panel.Reply(10, 12, 15, [(14, "74")])

        with patch.object(panel, "stream", stream):
            _, _, _, writers = panel.beside(["picture"])
        self.assertEqual(len(writers), 4)

    def test_overlap_requires_a_cold_and_concurrent_second_answer(self):
        for label, recorded, header, answer, wanted in (
            ("overlap", True, 15, "74", True),
            ("serial", True, 20, "74", False),
            ("cached", False, 15, "74", False),
            ("wrong image", True, 15, "47", False),
        ):
            with self.subTest(label=label), TemporaryDirectory() as directory:
                out = Path(directory)
                wire = out / "exact.encoder-wire.txt"
                wire.write_text("OK rows\n" * 7)
                first = panel.Reply(10, 12, 20, [(18, "47"), (19, ", 83")])

                def beside(parts, on_header):
                    on_header()
                    return first, 10, 18, []

                def stream(parts, tokens, timeout):
                    self.assertEqual(parts, ["second picture"])
                    if recorded:
                        with wire.open("a") as file:
                            file.write("OK rows\n")
                    return panel.Reply(13, header, 22, [(21, answer)])

                with patch.multiple(panel, OUT=out, beside=beside, stream=stream), patch.object(panel, "verdict") as verdict:
                    panel.overlap_probe("exact", ["seven pictures"], ["second picture"], (74,))
                self.assertEqual(verdict.call_args.args[:2], ("OVERLAP-exact", wanted))

    def test_fused_service_checks_the_worker_log(self):
        for used in (True, False):
            with self.subTest(used=used), TemporaryDirectory() as directory:
                out = Path(directory)
                (out / "fused.engine.log").write_text("using fused CUDA attention" if used else "blocked attention")
                (out / "fused.encoder-wire.txt").write_text("PAIR_OK 194 194 100\n")
                answer = panel.Reply(10, 12, 15, [(14, "56, 92")])
                with patch.multiple(panel, OUT=out, served_full=lambda *_: True, image_part=lambda *_: None,
                                    stream=lambda *_: answer), patch.object(panel, "verdict") as verdict:
                    panel.served_panel("fused")
                self.assertEqual([call.args[:2] for call in verdict.call_args_list],
                                 [("FUSED-served", used), ("SERVED-fused", used), ("CROPS-fused", True)])


if __name__ == "__main__":
    unittest.main()
