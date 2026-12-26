"""FNX_DS41_DRAFT_FIRST: an admission brings no token, a request's first one comes out of the window its slot shares with the others.  The fake
engine of front/test_parallel.py answers so with --joined; the tests of both files run once more against it.  And with --in-row, FNX_READS_IN_ROW: the answer
comes before the read is over, each line has its request's number, there is a limit for who has no word, and who comes first is served first."""
import unittest

import front.test_parallel as tp
import front.test_parallel_yield as ty


class Joined:
    def start(self, *args, more=(), **kw):
        super().start(*args, more=[*more, "--joined"], **kw)


class JoinedService(Joined, tp.ParallelService):
    def test_a_reply_of_one_token(self):
        self.start(2, more=["--nosolo"])
        r = self.chat("one", max_tokens=1)
        self.assertEqual((r["choices"][0]["finish_reason"], r["usage"]["completion_tokens"]), ("length", 1))
        self.assertEqual(r["choices"][0]["message"]["content"], "o")
        r = self.chat("two")
        self.assertEqual((r["choices"][0]["finish_reason"], r["choices"][0]["message"]["content"]), ("stop", "ok, done."))

    def test_the_slot_holds_the_prompt_and_what_it_was_fed(self):
        self.start(2, more=["--nosolo"])
        self.chat("one")
        held = [h for h in self.engine.slot_held if h]
        self.assertEqual(len(held), 1)
        self.assertEqual(bytes(held[0][-9:]).decode(), "ok, done.")   # (all but the stop token)


class JoinedServiceYield(Joined, ty.ParallelServiceYield):
    pass


class InRowService(tp.InOrder, JoinedService):
    def start(self, *args, more=(), **kw):
        super().start(*args, more=[*more, *(["--in-row", "--numbers", "--waits"] if kw.get("fit") != 0 else [])], **kw)     # (none of it without slots)
        self.engine.limit_of_one(30.0)

    def test_the_slot_holds_the_prompt_and_what_it_was_fed(self):
        super().test_the_slot_holds_the_prompt_and_what_it_was_fed()
        self.assertEqual((self.engine.stream_silence_s, self.engine.run.work.in_line), (300.0, True))


if __name__ == "__main__":
    unittest.main()
