"""A GGUF's layout as text: its metadata (the values of the tokenizer's merges, types and scores, of string arrays and of
multi-line strings left out, their keys kept; integer arrays of more than 1024 values and the tokenizer's tokens as their
length and hash) and every tensor's name, type and shape, from the header alone, so a file's first bytes are enough
(`curl -r 0-67108863` of a shard on the Hub).

    python3 -I tools/gguf_layout.py FILE [FILE ...] > layout.txt

The metadata is the first file's (a split model's later shards repeat only split.*); the tensors are every file's, a
name in one file only. Lines, sorted within each kind:
    kv KEY int|float|str|ints|floats VALUE...
    kv KEY ihash N MIN MAX DISTINCT HASH  (an integer array of more than 1024 values: ds41's engram.token_map)
    kv KEY shash N HASH                   (tokenizer.ggml.tokens)
    kv KEY other                          (a key whose value is left out)
    f NO COUNT TENSORS HELD               (each file, in the order given: split.no, split.count, split.tensors.count
                                           (0, 1 and its own count for a file not split) and the tensors it holds)
    t NAME TYPE NE0 [NE1 [NE2 [NE3]]]
HASH is FNV-1a 64, 16 hex digits, over each value as a little-endian int64, or over each token as its length (a
little-endian u64) and then its bytes. src/gguf_layout.hpp reads this back for the contract tests
(tools/nano_contract_test.cpp, tools/ds41_contract_test.cpp), so a real file's layout checks without the file.
"""
import struct
import sys

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 20: "IQ4_NL",
         21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 30: "BF16", 39: "MXFP4", 65: "VTQ_T2P5"}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
SKIP = ("tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.scores", "tokenizer.chat_template")
HASHED_STRS = ("tokenizer.ggml.tokens",)
SUM_PAST = 1024
FNV_BASIS, FNV_PRIME, MASK = 0xcbf29ce484222325, 0x100000001b3, (1 << 64) - 1


def fnv1a(h, data):
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK
    return h


class Header:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.path = path

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise SystemExit(f"gguf_layout: {self.path} ends inside its header: fetch more of it")
        return b

    def get(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def raw(self):
        return self.read(self.get("<Q"))

    def string(self):
        return self.raw().decode("utf-8", "replace")

    def value(self, t):
        if t == 8:
            return "str", self.string()
        if t == 9:
            et, n = self.get("<I"), self.get("<Q")
            if et == 8:
                return "strs", [self.raw() for _ in range(n)]
            if et not in SCALARS:
                raise SystemExit(f"gguf_layout: {self.path}: array of type {et}")
            fmt = SCALARS[et]
            vals = struct.unpack("<%d%s" % (n, fmt[1]), self.read(n * struct.calcsize(fmt)))
            if et in (6, 12):
                return "floats", list(vals)
            # u64 as the int64 the C++ reader holds (Gguf::int_arrays_), so both take the same min and max
            return "ints", [v - (1 << 64) if et == 10 and v >= 1 << 63 else int(v) for v in vals]
        if t not in SCALARS:
            raise SystemExit(f"gguf_layout: {self.path}: value of type {t}")
        v = self.get(SCALARS[t])
        return ("float" if t in (6, 12) else "int"), v


def layout(path):
    h = Header(path)
    if h.read(4) != b"GGUF":
        raise SystemExit(f"gguf_layout: {path} is not a GGUF")
    h.get("<I")
    n_t, n_kv = h.get("<Q"), h.get("<Q")
    kv = {}
    for _ in range(n_kv):
        k = h.string()
        kind, v = h.value(h.get("<I"))
        kv[k] = (kind, v)
    ts = []
    for _ in range(n_t):
        name = h.string()
        ne = [h.get("<Q") for _ in range(h.get("<I"))]
        t = h.get("<I")
        h.get("<Q")
        if t not in TYPES:
            raise SystemExit(f"gguf_layout: {path}: tensor {name} has type {t}, not one this tool names")
        ts.append((name, TYPES[t], ne))
    split = [kv.get(k, (None, None))[1] for k in ("split.no", "split.count", "split.tensors.count")]
    if split[1] is None:
        split = [0, 1, n_t]
    return kv, ts, (*split, n_t)


def ihash(v):
    h = fnv1a(FNV_BASIS, struct.pack("<%dQ" % len(v), *[x & MASK for x in v]))
    return f"{len(v)} {min(v)} {max(v)} {len(set(v))} {h:016x}"


def shash(v):
    h = FNV_BASIS
    for s in v:
        h = fnv1a(fnv1a(h, struct.pack("<Q", len(s))), s)
    return f"{len(v)} {h:016x}"


def main(paths):
    if not paths:
        raise SystemExit(__doc__)
    kv, tensors, f0 = layout(paths[0])
    files = [f0]
    seen = {name: paths[0] for name, _, _ in tensors}
    for p in paths[1:]:
        _, ts, f = layout(p)
        for name, _, _ in ts:
            if name in seen:
                raise SystemExit(f"gguf_layout: tensor {name} is in both {seen[name]} and {p}")
            seen[name] = p
        tensors += ts
        files.append(f)
    out = []
    for k in sorted(kv):
        kind, v = kv[k]
        if k.startswith("split."):
            continue
        if k in HASHED_STRS and kind == "strs":
            out.append(f"kv {k} shash {shash(v)}")
        elif k in SKIP or kind == "strs" or (kind == "str" and any(c in v for c in "\n\r")):
            out.append(f"kv {k} other")
        elif kind == "str":
            out.append(f"kv {k} str {v}")
        elif kind == "ints" and len(v) > SUM_PAST:
            out.append(f"kv {k} ihash {ihash(v)}")
        elif kind == "ints":
            out.append(f"kv {k} ints {' '.join(str(int(x)) for x in v)}")
        elif kind == "floats":
            out.append(f"kv {k} floats {' '.join(repr(float(x)) for x in v)}")
        else:
            out.append(f"kv {k} {kind} {int(v) if kind == 'int' else repr(float(v))}")
    for no, count, total, held in files:
        out.append(f"f {no} {count} {total} {held}")
    for name, t, ne in sorted(tensors):
        out.append(f"t {name} {t} {' '.join(map(str, ne))}")
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
