"""Compare WP2 residual records with the two-card Engine prefix checker.

Run through remote.sh (build kind). Relative L2 is over all requested positions
of a layer; --rtol is an explicit diagnostic threshold, not an inferred model bar.
"""
import argparse
import math
import struct
from pathlib import Path


def residual(path):
    raw = path.read_bytes()
    if len(raw) < 4:
        raise ValueError(f"{path}: short record")
    length, = struct.unpack_from("<I", raw)
    if length != 8 or raw[4:12] != b"residual":
        raise ValueError(f"{path}: expected residual")
    rank, = struct.unpack_from("<I", raw, 12)
    if rank != 2 or struct.unpack_from("<qq", raw, 16) != (5120, 4):
        raise ValueError(f"{path}: expected four streams of 5120")
    if len(raw) != 32 + 20480 * 4:
        raise ValueError(f"{path}: wrong payload length")
    x = struct.unpack_from("<20480f", raw, 32)
    if any(not math.isfinite(v) for v in x):
        raise ValueError(f"{path}: nonfinite residual")
    return x


def stream_residuals(path, positions, hi):
    """fnx_run check's chunked records, retaining only requested residual rows."""
    out = {}
    cursor = [0] * hi
    size = path.stat().st_size
    with path.open("rb") as f:
        while f.tell() < size:
            header = f.read(4)
            if len(header) != 4:
                raise ValueError(f"{path}: truncated header")
            length, = struct.unpack("<I", header)
            if not 1 <= length <= 256:
                raise ValueError(f"{path}: invalid record name length")
            name = f.read(length).decode("ascii")
            rank_raw = f.read(4)
            if len(rank_raw) != 4 or struct.unpack("<I", rank_raw)[0] != 2:
                raise ValueError(f"{path}: expected rank two")
            dims = f.read(16)
            if len(dims) != 16:
                raise ValueError(f"{path}: truncated dimensions")
            width, rows = struct.unpack("<qq", dims)
            if width not in (5120, 20480) or not 1 <= rows <= 16:
                raise ValueError(f"{path}: invalid window shape")
            start = f.tell()
            end = start + width * rows * 4
            if end > size:
                raise ValueError(f"{path}: truncated payload")
            if name.startswith("residual-"):
                layer = int(name.removeprefix("residual-"))
                if not 0 <= layer < hi or width != 20480:
                    raise ValueError(f"{path}: unexpected residual layer/width")
                for p in positions:
                    if cursor[layer] <= p < cursor[layer] + rows:
                        f.seek(start + (p - cursor[layer]) * width * 4)
                        x = struct.unpack("<20480f", f.read(width * 4))
                        if any(not math.isfinite(v) for v in x):
                            raise ValueError(f"{path}: nonfinite residual")
                        out[layer, p] = x
                cursor[layer] += rows
            f.seek(end)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference")
    ap.add_argument("engine")
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--rtol", type=float)
    ap.add_argument("--stream", action="store_true", help="engine is fnx_run check's combined record file")
    a = ap.parse_args()
    positions = [int(p) for p in a.positions.split(",")]
    if not 1 <= a.hi <= 40 or not positions or len(positions) > 256 or min(positions) < 0:
        raise ValueError("invalid layer/position range")
    if a.rtol is not None and (not math.isfinite(a.rtol) or a.rtol < 0):
        raise ValueError("invalid relative tolerance")
    first = None
    stream = stream_residuals(Path(a.engine), positions, a.hi) if a.stream else None
    for layer in range(a.hi):
        error = norm = maximum = 0.0
        for p in positions:
            x = residual(Path(f"{a.reference}-l{layer}-p{p}.bin"))
            y = stream[layer, p] if stream is not None else residual(Path(f"{a.engine}-l{layer}-p{p}.bin"))
            error += math.fsum((u-v)**2 for u, v in zip(x, y))
            norm += math.fsum(u*u for u in x)
            maximum = max(maximum, max(abs(u-v) for u, v in zip(x, y)))
        relative = math.sqrt(error / norm) if norm else (math.inf if error else 0.0)
        print(f"layer {layer:2d}: relative_L2 {relative:.9g} max_abs {maximum:.9g}")
        if a.rtol is not None and relative > a.rtol and first is None:
            first = layer
    if a.rtol is not None:
        print(f"first layer above relative_L2 {a.rtol}: {first}")
        return int(first is not None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
