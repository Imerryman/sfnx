"""Block-bootstrap the gate with the measured Q2 read-gate score deltas."""
from pathlib import Path

import numpy as np

from quality import judge, judge_fault, judge_prefix


def sample(random, reads, count):
    blocks = random.integers(len(reads), size=(count + 31) // 32)
    return reads[blocks].reshape(-1, 3)[:count].T


def rehearsal():
    data = np.loadtxt(Path(__file__).with_name("read-gate-spread.csv"), delimiter=",")
    # The two recorded conversations have different rounding spreads.
    # Sample each separately and keep the 32 successive tokens of a read together.
    sources = [data[data[:, 0] % 2 == part, 3:].reshape(-1, 32, 3) for part in (1, 0)]
    assert sum(len(part) for part in sources) == 56
    random = np.random.default_rng(124107)
    results = []
    for _ in range(200):
        cases = []
        for reads, count in zip(sources, (559, 560), strict=True):
            distance, cost, moved = sample(random, reads, count)
            text, _, _ = sample(random, reads, count)
            cases.append((distance, cost, text, moved))
        okay, _ = judge(*(np.concatenate(values) for values in zip(*cases, strict=True)))
        okay &= all(judge_prefix(distance[:192], cost[:192])[0] for distance, cost, _, _ in cases)
        # The stopped-read comparison has a similarly short continuation.
        # The same conservative KL and NLL rules apply to those score rows.
        distance, cost, _ = sample(random, sources[0], 85)
        okay &= judge_prefix(distance, cost)[0]
        results.append(okay)
    passed = sum(results)
    print(f"Measured spread (1226-124107-gate, block bootstrap): {passed}/200 healthy builds pass", flush=True)
    assert passed >= 196

    # Crossing the absolute cap alone cannot validate a planted fault.
    text = np.full(192, .002)
    healthy = np.full(192, .001)
    assert not judge_fault(np.full(192, .0055), healthy, text)[0]
    assert not judge_fault(np.full(192, .007), healthy * 3, text)[0]
    assert judge_fault(np.full(192, .0091), healthy * 3, text)[0]


if __name__ == "__main__":
    rehearsal()
