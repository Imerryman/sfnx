"""CPU check of the compensated products and tiled online softmax."""
import numpy as np


def split(x):
    maximum = np.max(np.abs(x))
    exponent = np.frexp(maximum)[1] - 1 if maximum else 0
    scale = np.ldexp(np.float32(1), exponent)
    return pair(x / scale), scale


def pair(x):
    high = x.astype(np.float16).astype(np.float32)
    return high, ((x - high) * 2048).astype(np.float16).astype(np.float32)


def dot(left, right):
    a, lo_a = left
    b, lo_b = right
    return a @ b + (a @ lo_b + lo_a @ b) / 2048


def online(query, keys, values):
    q, q_scale = split(query)
    maximum = np.full((len(query), 1), -np.inf, dtype=np.float32)
    total = np.zeros_like(maximum)
    output = np.zeros_like(query)
    for start in range(0, len(keys), 16):
        k, k_scale = split(keys[start:start + 16].T)
        v, v_scale = split(values[start:start + 16])
        scores = dot(q, k) * (q_scale * k_scale / 8)
        next_max = np.maximum(scores.max(axis=1, keepdims=True), maximum)
        shift = np.exp(maximum - next_max)
        weights = np.exp(scores - next_max)
        total = total * shift + weights.sum(axis=1, keepdims=True)
        output = output * shift + dot(pair(weights), v) * v_scale
        maximum = next_max
    return output / total


def main():
    rng = np.random.default_rng(10927)
    for length in (1, 15, 16, 17, 129):
        q = rng.normal(size=(11, 64)).astype(np.float32)
        k = rng.normal(size=(length, 64)).astype(np.float32)
        v = rng.normal(size=(length, 64)).astype(np.float32)
        for key_scale, value_scale in ((1., 1.), (16., .001), (.01, 2.**19), (0., 2.**-20)):
            keys, values = k * key_scale, v * value_scale
            scores = q.astype(np.float64) @ keys.astype(np.float64).T / 8
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            expected = weights @ values / weights.sum(axis=1, keepdims=True)
            actual = online(q, keys, values)
            relative = np.linalg.norm(expected - actual, axis=1) / np.linalg.norm(expected, axis=1)
            assert relative.max() < 2e-5, (length, key_scale, value_scale, relative)
    print("PASS compensated attention math, incomplete tiles and large value scales")


if __name__ == "__main__":
    main()
