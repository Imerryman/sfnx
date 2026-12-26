import math
import os
from pathlib import Path
import subprocess
import sys
from unittest import TestCase, main

import numpy as np

from run import accuracy_passes, pause_regressions, top64_kl

class CardPolicy(TestCase):
    def test_each_accuracy_limit_is_independent(self):
        self.assertTrue(accuracy_passes(.005, .95, .005))
        self.assertFalse(accuracy_passes(.00501, 1.0, 0.0))
        self.assertFalse(accuracy_passes(0.0, .9499, 0.0))
        self.assertFalse(accuracy_passes(0.0, 1.0, .00501))

    def test_pause_compares_the_same_lane(self):
        self.assertFalse(pause_regressions([.15, 1.3], [1.0, 1.3]))
        self.assertEqual(len(pause_regressions([.15, 1.3], [1.01, 1.31])), 2)
        self.assertFalse(pause_regressions([.15], [.8]))

    def test_kl_matches_the_lab_judge_on_shared_and_pooled_mass(self):
        cpu_path, run_path = Path("cpu.lgr"), Path("run.lgr")
        import struct
        cpu = [0.6, 0.3, 0.1]
        candidate = np.array([.58, .11, .31])
        scores = {0: math.log(cpu[0]), 1: math.log(cpu[1])}
        for path, ids, probs in ((cpu_path, (0, 1), cpu), (run_path, (0, 2), candidate)):
            with path.open("wb") as file:
                file.write(struct.pack("<4sIiiiif", b"LGR1", 2, 1, 0, 1, 0, 0.0))
                for i in ids:
                    file.write(struct.pack("<if", i, math.log(probs[i])))
        result = subprocess.check_output(
            [sys.executable, str(Path(os.environ["PREFIX"]) / "serve/ds41/judge.py"), "-", str(cpu_path), str(run_path)],
            text=True,
        )
        kl = top64_kl(np.log(candidate), 0.0, [0, 2], (0, 0.0, (0, 1), tuple(scores.values())))
        self.assertIn(f"KL mean {kl:.1e}", result)
        self.assertAlmostEqual(kl, .6 * math.log(.6/.58) + .4 * math.log(.4/.42))

if __name__ == "__main__":
    main()
