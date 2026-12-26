"""Negative controls for the decisions made on the real card output."""
import unittest

from run import DraftCounts, OpenTextControl, Reply, TEXT_CONTROL_GAP_CAP, draft_gate, first_difference


def reply(ids, gap=.01, block=DraftCounts(100, 50, 10), lookup=DraftCounts()):
    return Reply(ids, gaps=[(token, token + 1, gap) for token in ids],
                 offered=block.offered + lookup.offered, accepted=block.accepted + lookup.accepted,
                 block=block, lookup=lookup)


class Policy(unittest.TestCase):
    def test_checks_only_the_first_divergence_at_a_shared_prefix(self):
        baseline = reply([1, 3])
        self.assertIsNone(first_difference(reply([1, 3]), baseline, -1))
        self.assertEqual(first_difference(reply([2, 3]), baseline, .01), (0, .01))
        self.assertEqual(first_difference(reply([2, 99]), baseline, .01), (0, .01))
        self.assertEqual(first_difference(reply([1, 4]), baseline, .01), (1, .01))
        for ids, limit in (([2, 3], -1), ([2, 3], .009), ([7, 3], .1), ([1, 5], .1), ([1], .1)):
            with self.subTest(ids=ids, limit=limit), self.assertRaises(ValueError):
                first_difference(reply(ids), baseline, limit)

    def test_calibrates_from_a_speculative_and_target_only_control(self):
        plain = reply([1, 3], gap=.02, block=DraftCounts())
        self.assertEqual(first_difference(reply([2, 99]), plain), (0, .02))

    def test_opens_if_control_parts_above_the_rounding_cap(self):
        drafted = reply([2, 3])
        plain = reply([1, 3], gap=TEXT_CONTROL_GAP_CAP)
        self.assertEqual(first_difference(drafted, plain), (0, TEXT_CONTROL_GAP_CAP))
        plain = reply([1, 3], gap=TEXT_CONTROL_GAP_CAP + .001)
        with self.assertRaises(OpenTextControl):
            first_difference(drafted, plain)
        self.assertIsNone(first_difference(plain, plain))

    def test_needs_dspark_offers_with_both_outcomes(self):
        draft_gate(True, True, reply([1], block=DraftCounts(50, 49, 1)))
        draft_gate(True, False, reply([1], block=DraftCounts()))
        for block, lookup in ((DraftCounts(49, 25, 1), DraftCounts(100, 98, 2)),
                              (DraftCounts(100, 50, 0), DraftCounts(3, 2, 1)),
                              (DraftCounts(50, 0, 1), DraftCounts(3, 2, 1))):
            with self.subTest(block=block, lookup=lookup), self.assertRaises(ValueError):
                draft_gate(True, True, reply([1], block=block, lookup=lookup))
        for block, lookup in ((DraftCounts(1), DraftCounts()), (DraftCounts(), DraftCounts(1))):
            with self.subTest(block=block, lookup=lookup), self.assertRaises(ValueError):
                draft_gate(True, False, reply([1], block=block, lookup=lookup))


if __name__ == "__main__":
    unittest.main()
