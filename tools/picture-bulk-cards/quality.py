"""Fixed card limits for picture prefill and the stopped-read comparison."""
from pathlib import Path

import numpy as np

VOCAB = 129280
KL_RATIO = 3.0
KL_LIMIT = 0.005
NLL_LIMIT = 0.005
TAIL_ALLOWANCE = 0.003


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


def judge(distance, cost, text_rounding, moved_rounding):
    far, text_kl = distance.mean(), text_rounding.mean()
    limit = min(KL_LIMIT, KL_RATIO * text_kl)
    nll_ok, nll = nll_check(cost)
    tail = (distance > .1).mean() - (moved_rounding > .1).mean()
    tips = int(((distance > .3) & (moved_rounding <= .1)).sum())
    passed = far <= limit and nll_ok and tail <= TAIL_ALLOWANCE and tips == 0
    return passed, (f"KL={far:.7g} text_bulk_KL={text_kl:.7g} limit={limit:.7g} "
                    f"{nll} tail_delta={tail:+.5f} tips={tips}")


def judge_prefix(distance, cost):
    """Use only the absolute KL cap on the short healthy prefix."""
    far = distance.mean()
    nll_ok, nll = nll_check(cost)
    return far <= KL_LIMIT and nll_ok, f"KL={far:.7g} limit={KL_LIMIT:.7g} {nll}"


def judge_fault(distance, healthy, text_rounding):
    far, reference, text_kl = distance.mean(), healthy.mean(), text_rounding.mean()
    limit = KL_RATIO * text_kl
    passed = far > limit and far > reference and far >= KL_RATIO * reference
    return passed, (f"KL={far:.7g} healthy_KL={reference:.7g} "
                    f"text_bulk_KL={text_kl:.7g} 3x_text_limit={limit:.7g}")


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
    raw = np.fromfile(path, dtype=dtype)
    if kind == "win":
        return np.ldexp(e4m3(raw["codes"]), np.repeat(raw["scales"], 32, axis=1))
    codes = raw["codes"]
    nibbles = np.stack((codes & 15, codes >> 4), axis=-1).reshape(len(raw), -1)
    values = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])[nibbles]
    if kind == "cmp":
        return values * np.repeat(e4m3(raw["scales"]), 16, axis=1)
    return np.ldexp(values, np.repeat(raw["scales"].astype(np.int16) - 127, 32, axis=1))


def compare_state(before, after, kind):
    a, b = stored(before, kind), stored(after, kind)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("stored rows have unequal shapes or non-finite values")
    error = np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-6)
    mean, worst = float(error.mean()), float(error.max())
    limit = (.08, .35) if kind == "win" else (.12, .50)
    return mean <= limit[0] and worst <= limit[1], f"{kind} rows={len(a)} mean_rel_L2={mean:.6f} max={worst:.6f}"
