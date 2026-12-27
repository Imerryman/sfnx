"""Block-bootstrap the retest against measured Q2 read-gate rounding."""
from pathlib import Path

import numpy as np

from quality import judge, judge_fault


def sample(random, reads, count):
    blocks = random.integers(len(reads), size=(count + 31) // 32)
    return reads[blocks].reshape(-1, 2)[:count].T


def rehearsal():
    source = Path(__file__).with_name("read-gate-spread.csv")
    data = np.loadtxt(source, delimiter=",", usecols=(0, 3, 4))
    reads = [data[data[:, 0] % 2 == part, 1:].reshape(-1, 32, 2) for part in (1, 0)]
    assert sum(len(part) for part in reads) == 56
    random = np.random.default_rng(142547)
    passes = {"accuracy": 0, "resume": 0}
    for _ in range(200):
        for name, count in (("accuracy", 192), ("resume", 100)):
            observed, observed_nll, control = [], [], []
            for part in reads * 2:
                kl, nll = sample(random, part, count)
                moved, _ = sample(random, part, count)
                observed.append(kl)
                observed_nll.append(nll)
                control.append(moved)
            # The previous image run observed essentially equal mean KL for the
            # two arms. Sample independent blocks from the observed text spread
            # at that scale to rehearse sampling variation in both measurements.
            observed, cost, control = (np.concatenate(parts) for parts in (observed, observed_nll, control))
            scale = .00158 / data[:, 1].mean()
            passes[name] += judge(observed * scale, cost, control * scale)[0]
    for name, result in passes.items():
        print(f"Measured spread (1226-124107-gate, block bootstrap) {name}: {result}/200 healthy panels pass")
        assert result >= 196

    healthy = np.full(192, .00159)
    assert not judge_fault(np.full(192, .0047), healthy)[0]
    assert judge_fault(np.full(192, .0552), healthy)[0]
    assert judge_fault(np.full(192, .2168), healthy)[0]


if __name__ == "__main__":
    rehearsal()
