"""A small test model cut from Flash's GGUF files: the first blocks, the draft block and the head, byte for byte as they are, in one GGUF.

    python3 tools/gguf_cut.py MAIN-00001-of-0000N.gguf DRAFT.gguf OUT.gguf [--blocks 5] [--check] [--dry]

Blocks 0 to 4 hold every kind of block Flash has: GDP with a dense FFN (0, 1), GDP alone (2), attention with experts (3), GDP with experts (4). With
the draft block, as the block after them, the embeddings and the head that is 23 GB of the 243. What changes: the block counts and the per-block
lists, the draft block's number, the name, and split.* goes. The other keys and every tensor's bytes are copied. --check reads the result back and
compares each tensor with its source; --dry prints the plan and writes nothing. Only the standard library; 16 MB of memory. A build of the engine for
the cut file takes FNX_FLASH_BLOCKS=5 (src/nano_model.hpp)."""
import argparse, hashlib, re, struct, sys
from pathlib import Path

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STR, ARR, U32 = 8, 9, 4
CHUNK = 1 << 24
P = "nemochonk."
LISTS = [P + k for k in ("attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length")]


class Shard:
    """one GGUF file: its keys as (type, raw bytes), its tensors as (dims, type, absolute offset, bytes)"""
    def __init__(s, path):
        s.path, s.f = path, open(path, "rb")
        magic, s.version, nt, nk = struct.unpack("<4sIQQ", s.f.read(24))
        if magic != b"GGUF" or s.version != 3: raise SystemExit(f"{path}: not a GGUF of version 3")
        s.kv = {}
        for _ in range(nk):
            k = s.text(); t = s.num("<I"); at = s.f.tell(); s.skip(t); end = s.f.tell()
            s.f.seek(at); s.kv[k] = (t, s.f.read(end - at))
        infos = []
        for _ in range(nt):
            name, nd = s.text(), s.num("<I")
            dims = struct.unpack(f"<{nd}Q", s.f.read(8 * nd)); infos.append((name, dims, s.num("<I"), s.num("<Q")))
        s.align = struct.unpack("<I", s.kv["general.alignment"][1])[0] if "general.alignment" in s.kv else 32
        base = pad(s.f.tell(), s.align)
        size = Path(path).stat().st_size
        order = sorted(infos, key=lambda i: i[3])
        s.tensors = {}
        for i, (name, dims, t, off) in enumerate(order):   # a tensor's bytes from its type and shape, checked against where the next begins
            n = nbytes(name, dims, t); s.tensors[name] = (dims, t, base + off, n)
            after = base + order[i + 1][3] if i + 1 < len(order) else size
            if not n <= after - base - off < n + s.align: raise SystemExit(f"{path}: {name} takes {n} bytes, the file leaves {after - base - off}")

    def num(s, q): return struct.unpack(q, s.f.read(struct.calcsize(q)))[0]
    def text(s): return s.f.read(s.num("<Q")).decode()

    def skip(s, t):
        if t == STR: s.f.seek(s.num("<Q"), 1)
        elif t == ARR:
            e, n = s.num("<I"), s.num("<Q")
            if e == STR:
                for _ in range(n): s.f.seek(s.num("<Q"), 1)
            else: s.f.seek(n * struct.calcsize(SCALAR[e]), 1)
        else: s.f.seek(struct.calcsize(SCALAR[t]), 1)


TYPES = {0: (1, 4), 1: (1, 2), 8: (32, 34), 30: (1, 2), 39: (32, 17)}   # F32, F16, Q8_0, BF16, MXFP4: values and bytes of a block
def nbytes(name, dims, t):
    if t not in TYPES: raise SystemExit(f"{name}: a tensor type this file is not expected to have ({t})")
    n, (per, size) = 1, TYPES[t]
    for d in dims: n *= d
    if dims[0] % per: raise SystemExit(f"{name}: rows of {dims[0]} are not whole blocks")
    return n // per * size
def pad(n, a): return (n + a - 1) // a * a
def s8(x): return struct.pack("<Q", len(x.encode())) + x.encode()


def shards_of(first):
    m = re.search(r"-00001-of-(\d{5})\.gguf$", first)
    return [Shard(first)] if not m else [Shard(first[:m.start()] + f"-{i:05d}-of-{m[1]}.gguf") for i in range(1, int(m[1]) + 1)]


def ints(raw):
    e, n = struct.unpack_from("<IQ", raw)
    return e, list(struct.unpack_from(f"<{n}{SCALAR[e][1]}", raw, 12))


def plan(main, draft, blocks):
    """the cut file's keys and its tensors as (name, dims, type, shard, offset, bytes), in the order they are written"""
    kv = {k: v for k, v in main[0].kv.items() if not k.startswith("split.")}
    trunk = struct.unpack("<I", kv[P + "block_count"][1])[0]
    if P + "nextn_predict_layers" in kv: raise SystemExit("the main file has a draft block of its own: this cuts Flash's two files")
    if struct.unpack("<I", draft.kv[P + "block_count"][1])[0] != trunk + 1: raise SystemExit("the draft file is not this model's")
    if not 0 < blocks < trunk: raise SystemExit(f"--blocks: 1 to {trunk - 1}")
    for k in LISTS:
        t, raw = draft.kv[k]                          # the draft file's lists go one block further than the main file's
        e, v = ints(raw)
        if v[:trunk] != ints(kv[k][1])[1]: raise SystemExit(f"{k}: the two files disagree")
        v = v[:blocks] + v[trunk:trunk + 1]
        kv[k] = (t, struct.pack(f"<IQ{len(v)}{SCALAR[e][1]}", e, len(v), *v))
    kv[P + "block_count"] = (U32, struct.pack("<I", blocks + 1))
    kv[P + "nextn_predict_layers"] = (U32, struct.pack("<I", 1))
    name = kv["general.name"][1][8:].decode() if "general.name" in kv else "a model"
    kv["general.name"] = (STR, s8(f"{name}, blocks 0-{blocks - 1} and the draft block of {trunk}"))
    out, seen = [], set()
    for sh in main:
        for n, (dims, t, off, size) in sh.tensors.items():
            m = re.match(r"blk\.(\d+)\.", n)
            if not m or int(m[1]) < blocks: out.append((n, dims, t, sh, off, size)); seen.add(n)
    for n, (dims, t, off, size) in draft.tensors.items():
        if n.startswith(f"blk.{trunk}."): out.append((f"blk.{blocks}." + n.split(".", 2)[2], dims, t, draft, off, size))
        elif n not in seen: raise SystemExit(f"{n}: in the draft file only")
    return kv, out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("main"), a.add_argument("draft"), a.add_argument("out")
    a.add_argument("--blocks", type=int, default=5), a.add_argument("--check", action="store_true"), a.add_argument("--dry", action="store_true")
    a = a.parse_args()
    main_, draft = shards_of(a.main), Shard(a.draft)
    kv, ts = plan(main_, draft, a.blocks)
    align, head, at = main_[0].align, bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(ts), len(kv))), 0
    for k, (t, raw) in kv.items(): head += s8(k) + struct.pack("<I", t) + raw
    where = []
    for n, dims, t, _, _, size in ts:
        head += s8(n) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, t, at)
        where.append(at); at = pad(at + size, align)
    base = pad(len(head), align)
    print(f"{len(ts)} tensors, {(base + at) / 1e9:.1f} GB: " + ", ".join(f"block {b} {sum(x[5] for x in ts if x[0].startswith(f'blk.{b}.')) / 1e9:.1f}" for b in range(a.blocks + 1)))
    if a.dry: return
    if Path(a.out).exists(): raise SystemExit(f"{a.out} exists")
    whole = hashlib.sha256()
    with open(a.out + ".part", "wb") as o:
        def put(b): o.write(b); whole.update(b)
        put(bytes(head) + bytes(base - len(head)))
        for i, (n, dims, t, sh, off, size) in enumerate(ts):
            sh.f.seek(off); left = size
            while left:
                b = sh.f.read(min(CHUNK, left))
                if not b: raise SystemExit(f"{sh.path} ends inside {n}")
                put(b); left -= len(b)
            put(bytes(pad(where[i] + size, align) - where[i] - size))
    if a.check:
        new = Shard(a.out + ".part")
        for n, dims, t, sh, off, size in ts:
            d, t2, off2, size2 = new.tensors[n]
            if (tuple(d), t2, size2) != (tuple(dims), t, size): raise SystemExit(f"{n}: written with another shape or type")
            sh.f.seek(off), new.f.seek(off2)
            for k in range(0, size, CHUNK):
                if sh.f.read(min(CHUNK, size - k)) != new.f.read(min(CHUNK, size - k)): raise SystemExit(f"{n}: other bytes than its source")
        print("read back: every tensor as in its source")
    Path(a.out + ".part").rename(a.out)
    print(whole.hexdigest(), a.out)


if __name__ == "__main__":
    sys.exit(main())
