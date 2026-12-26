"""Negative controls for the decisions run.py will make on real card output."""
import unittest

from run import Reply, draft_gate, differences


def reply(ids, gap=.01, offered=100, accepted=50):
    return Reply(ids, gaps=[(token, token + 1, gap) for token in ids], offered=offered, accepted=accepted)


class Policy(unittest.TestCase):
    def test_tolerates_only_a_runner_up_within_the_control_margin(self):
        baseline = reply([1, 3])
        self.assertEqual(differences(reply([1, 3]), baseline, -1), [])
        self.assertEqual(differences(reply([2, 3]), baseline, .01), [(0, .01)])
        self.assertEqual(differences(reply([2, 4]), baseline, .01), [(0, .01), (1, .01)])
        for ids, limit in (([2, 3], -1), ([2, 3], .009), ([7, 3], .1), ([2, 5], .1), ([1], .1)):
            with self.subTest(ids=ids, limit=limit), self.assertRaises(ValueError):
                differences(reply(ids), baseline, limit)

    def test_enforces_both_outcomes_and_count(self):
        draft_gate(True, True, reply([1], offered=50, accepted=49))
        draft_gate(True, False, reply([1], offered=0, accepted=0))
        for enabled, offered, accepted in ((True, 49, 25), (True, 50, 50), (True, 50, 0), (False, 1, 0)):
            with self.subTest(enabled=enabled, offered=offered, accepted=accepted), self.assertRaises(ValueError):
                draft_gate(True, enabled, reply([1], offered=offered, accepted=accepted))


if __name__ == "__main__":
    unittest.main()
