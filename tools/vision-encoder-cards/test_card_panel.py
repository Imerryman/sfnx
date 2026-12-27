"""CPU fixtures for the card gate's writer timing and picture concurrency."""

from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

front = ModuleType("front.server")
front.load_tokenizer = None
with patch.dict(sys.modules, {"front.server": front}):
    import panel
    import overlap_cards


class WordTokenizer:
    def encode(self, text, parse_special=False):
        return text.split()


class CardPanelTest(unittest.TestCase):
    def test_silent_writer_fails_the_control(self):
        writer = panel.Reply(0, 0, 10, [(1, "WRITER-0"), (9, "gone quiet")])
        with self.assertRaisesRegex(ValueError, "no tokens"):
            panel.writer_control_rates([writer], WordTokenizer(), 2, 8)

    def test_overlap_compares_arrivals_to_actual_first_encode(self):
        def timeline(second=11.1, text=11.2):
            return {"first": {"arrived": [9], "queued": [9.5], "acquired": [9.75],
                              "encoding": [10], "encoded": [12]},
                    "second": {"arrived": [second], "queued": [max(11.5, second + .125)], "acquired": [12.25],
                               "encoding": [12.5], "encoded": [14]}, "text": {"arrived": [text]}}

        self.assertEqual(overlap_cards.encoder_waits(timeline()), {"first": .25, "second": .75})
        for events in (timeline(second=12), timeline(text=12.1)):
            with self.assertRaisesRegex(ValueError, "missed the first picture"):
                overlap_cards.encoder_waits(events)
        cached = timeline()
        del cached["second"]["encoding"]
        with self.assertRaisesRegex(ValueError, "uncached encoder call"):
            overlap_cards.encoder_waits(cached)

    def test_traced_front_records_the_real_queue_and_worker_boundaries(self):
        class Service:
            def begin_request(self, route, req):
                return req

            @contextmanager
            def _turn(self, cancel=None, lock=None):
                yield

        class Vision:
            def _readline(self, timeout, what):
                return "OK 968 968 1 100"

        label = "overlap/0/first"

        def main(argv):
            service = Service()
            self.assertEqual(service.begin_request("/v1/chat/completions", {"user": label}), {"user": label})
            with service._turn():
                self.assertEqual(Vision()._readline(1, "the image could not be read"), "OK 968 968 1 100")
            return 0

        package = ModuleType("front")
        package.server = SimpleNamespace(Service=Service, Vision=Vision, main=main)
        with TemporaryDirectory() as directory, patch.dict(sys.modules, {"front": package}):
            trace = Path(directory) / "trace.jsonl"
            self.assertEqual(overlap_cards.traced_front(trace, []), 0)
            events = overlap_cards.trace_events(trace)[label]
        self.assertEqual(list(events), ["arrived", "queued", "acquired", "encoding", "encoded"])

    def test_overlap_recommendation_requires_speed_pauses_and_answers(self):
        def trial(times, pause=.2, answers=("13", "27", "READ-65")):
            return overlap_cards.Trial(times, (pause,), answers, True)

        off = [trial((1, 2, 3))] * 3
        with patch.object(panel, "verdict"):
            self.assertTrue(overlap_cards.compare(off, [trial((1, 2, 2))] * 2 + [trial((1, 2, 4))]))
            self.assertFalse(overlap_cards.compare(off, [trial((1, 2, 2.5))] * 3))
            self.assertFalse(overlap_cards.compare(off, [trial((1, 2, 2), pause=.21)] * 3))
            self.assertFalse(overlap_cards.compare(off, [trial((1, 2, 2), answers=("13", "13", "READ-65"))] * 3))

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
