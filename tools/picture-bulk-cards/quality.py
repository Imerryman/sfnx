"""Fixed card limits for picture prefill and the stopped-read comparison."""
from pathlib import Path

import numpy as np

VOCAB = 129280
CONTROL_RATIO = 1.5
FAULT_RATIO = 3.0
NLL_LIMIT = 0.005
WINDOW_LAYERS = 40
PACKED_LAYERS = {2: 2, 8: 2, 14: 2, 20: 1}


def rows(path, count, vocab=VOCAB):
    if Path(path).stat().st_size != count * vocab * 4:
        raise ValueError(f"{path}: missing or extra score rows")
    return np.memmap(path, dtype="<f4", mode="r", shape=(count, vocab))


def log_probs(rows):
    fp64 = rows.astype(np.float64)
    if not np.isfinite(fp64).all():
        raise ValueError("non-finite logit")
    fp64 -= fp64.max(axis=1, keepdims=True)
    return fp64 - np.log(np.exp(fp64).sum(axis=1, keepdims=True))


def kl(reference, candidate):
    return np.maximum(0, np.sum(np.exp(reference) * (reference - candidate), axis=1))


def score_rows(reference, candidate, forced=None):
    """Per-token KL and optional teacher-forced NLL change."""
    distance, cost = [], []
    for start in range(0, len(candidate), 8):
        end = min(start + 8, len(candidate))
        a, b = (log_probs(x[start:end]) for x in (reference, candidate))
        distance.extend(kl(a, b))
        if forced is not None:
            index = np.arange(end - start), forced[start:end]
            cost.extend(a[index] - b[index])
    return np.asarray(distance), np.asarray(cost)


def nll_check(cost):
    delta = cost.mean()
    error = cost.std(ddof=1) / np.sqrt(len(cost))
    limit = NLL_LIMIT + 2 * error
    return delta <= limit, f"NLL_delta={delta:+.6f} NLL_SE={error:.6f} NLL_limit={limit:.6f}"


def judge(distance, cost, moved):
    far, control = distance.mean(), moved.mean()
    nll_ok, nll = nll_check(cost)
    limit = CONTROL_RATIO * control
    return far <= limit and nll_ok, f"KL={far:.7g} moved_KL={control:.7g} limit={limit:.7g} {nll}"


def judge_fault(distance, healthy):
    far, reference = distance.mean(), healthy.mean()
    passed = far > reference and far >= FAULT_RATIO * reference
    return passed, f"KL={far:.7g} healthy_KL={reference:.7g} limit={FAULT_RATIO * reference:.7g}"


def e4m3(codes):
    code = codes & 127
    exp = (code >> 3).astype(np.int16)
    mant = code & 7
    mag = np.where(exp == 0, np.ldexp(mant.astype(float), -9), np.ldexp(1 + mant / 8, exp - 7))
    return np.where(codes & 128, -mag, mag)


def stored(path, kind):
    sizes = {"win": (512, 16, "<i2"), "cmp": (256, 32, "u1"), "key": (64, 4, "u1")}
    codes, scales, scale_kind = sizes[kind]
    dtype = np.dtype([("codes", "u1", (codes,)), ("scales", scale_kind, (scales,))])
    if not Path(path).stat().st_size or Path(path).stat().st_size % dtype.itemsize:
        raise ValueError(f"{path}: missing or short stored row")
    return np.fromfile(path, dtype=dtype)


def decode(raw, kind):
    if kind == "win":
        return np.ldexp(e4m3(raw["codes"]), np.repeat(raw["scales"], 32, axis=1))
    codes = raw["codes"]
    nibbles = np.stack((codes & 15, codes >> 4), axis=-1).reshape(len(raw), -1)
    values = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])[nibbles]
    if kind == "cmp":
        return values * np.repeat(e4m3(raw["scales"]), 16, axis=1)
    return np.ldexp(values, np.repeat(raw["scales"].astype(np.int16) - 127, 32, axis=1))


def compare_state(folder, cases, window_rows, text_edge):
    errors = {}
    exact = True
    for name, (_, prompt, _) in cases.items():
        with (folder / f"{name}.sve").open("rb") as file:
            picture_rows = int.from_bytes(file.read(8)[4:], "little")
        end = len(prompt) + picture_rows - 2
        first = end - window_rows
        if first < 0 or not first <= text_edge < end:
            raise ValueError(f"{name}: state dump misses the picture boundary at {text_edge}")
        for kind in ("win", "cmp", "key"):
            raw = [stored(folder / f"{name}-{arm}.{kind}", kind)
                   for arm in ("straight", "resumed", "straight-moved")]
            counts = ({layer: window_rows for layer in range(WINDOW_LAYERS)} if kind == "win" else
                      {layer: end // ratio - first // ratio for layer, ratio in PACKED_LAYERS.items()})
            if any(len(records) != sum(counts.values()) for records in raw):
                raise ValueError(f"{name}: wrong layer layout in {kind} dump")
            start = 0
            for layer, count in counts.items():
                a, b, c = (records[start:start + count] for records in raw)
                start += count
                if layer == 0:
                    exact &= a.tobytes() == b.tobytes()
                    continue
                a, b, c = (decode(records, kind) for records in (a, b, c))
                if not all(np.isfinite(array).all() for array in (a, b, c)):
                    raise ValueError(f"{name}: non-finite stored {kind} layer {layer}")
                norm = np.maximum(np.linalg.norm(a, axis=1), 1e-6)
                pair = np.stack([np.linalg.norm(a - other, axis=1) / norm for other in (b, c)])
                errors.setdefault((kind, layer), []).append(pair)
    report = []
    for (kind, layer), parts in errors.items():
        resumed, moved = np.concatenate(parts, axis=1)
        mean, peak = resumed.mean(), resumed.max()
        mean_limit, peak_limit = CONTROL_RATIO * moved.mean(), CONTROL_RATIO * moved.max()
        if mean > mean_limit or peak > peak_limit:
            report.append(f"{kind} layer={layer} mean={mean:.6g}/{mean_limit:.6g} peak={peak:.6g}/{peak_limit:.6g}")
    return exact and not report, f"layer0_exact={exact} layers_checked={len(errors) + 1} outside={len(report)} " + " ".join(report)
