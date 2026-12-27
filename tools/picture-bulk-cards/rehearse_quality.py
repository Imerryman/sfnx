"""Block-bootstrap the retest against measured Q2 read-gate rounding."""
from pathlib import Path

import numpy as np

from quality import judge, judge_fault


def sample(random, reads, count):
    blocks = random.integers(len(reads), size=(count + 31) // 32)
    return reads[blocks].reshape(-1, 3)[:count].T


def rehearsal():
    source = Path(__file__).with_name("read-gate-spread.csv")
    data = np.loadtxt(source, delimiter=",", usecols=(0, 3, 4, 6))
    reads = [data[data[:, 0] % 2 == part, 1:].reshape(-1, 32, 3) for part in (1, 0)]
    assert sum(len(part) for part in reads) == 56
    random = np.random.default_rng(142547)
    for name, count in (("accuracy", 192), ("resume", 100)):
        paired_passes = independent_passes = 0
        for _ in range(200):
            panels = []
            for part in reads * 2:
                kl, nll, paired = sample(random, part, count)
                _, _, independent = sample(random, part, count)
                panels.append((kl, nll, paired, independent))
            observed, cost, paired, independent = (np.concatenate(parts) for parts in zip(*panels, strict=True))
            # Use the previous picture run's means. Keep the dependence on
            # prompt and position in the paired arms. Independently sampled
            # control blocks also show sensitivity to a less matched control.
            observed *= .00159 / data[:, 1].mean()
            control_scale = .00158 / data[:, 3].mean()
            paired_passes += judge(observed, cost, paired * control_scale)[0]
            independent_passes += judge(observed, cost, independent * control_scale)[0]
        print(f"Measured spread (1226-124107-gate, block bootstrap) {name}: "
              f"{paired_passes}/200 paired, {independent_passes}/200 independent healthy panels pass")
        assert paired_passes >= 196

    healthy = np.full(192, .00159)
    assert not judge_fault(np.full(192, .0047), healthy)[0]
    assert judge_fault(np.full(192, .0552), healthy)[0]
    assert judge_fault(np.full(192, .2168), healthy)[0]


if __name__ == "__main__":
    rehearsal()
