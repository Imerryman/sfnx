"""Mistral 5 Flash on six and eight V100s: what fits, and what a decode window and a prompt chunk should cost. The numbers
of docs/flash.md come from here. Derived, not measured: bytes from the GGUF's shapes, rates fitted to what Nano's windows
and the DS41 CPU pool measured on this box, routing from Nano's profile, as no Flash profile exists yet.

    python3 -I tools/flash_fit.py [data/expert-routes-nano.bin]

First the fit: the same model on Nano's shapes against its measured windows. Then each layout with Nano's routing (a
tenth of the picks spread evenly, for traffic the profile has not seen) and with even routing, the worst case.
"""
import random
import struct
import sys

GIB = 1 << 30
Q8 = 34 / 32                      # bytes a value, Q8_0
# Card time of a block: a fixed part (launches, waits, the ring's hops), the dense matrices and the experts at the rates
# they are read, and a cost for each row past the first. Fitted to Nano (check() below)
DENSE_BW, EXPERT_BW = 700e3, 400e3                     # bytes a microsecond
FIXED = {2: (78.0, 40.0), 4: (115.0, 58.0)}            # cards in the stage: a block with an FFN, one without
ROW_US = 12.0                                          # at Nano's 3,840-wide sum rows; scaled by the width
# the CPU pool, microseconds for an expert of 18.8 MB by its rows (DS41 shape, 36 threads; past 3 rows it is arithmetic)
POOL = [(1, 141.0), (3, 163.0), (6, 260.0)]
CALL_US = 15.0                                         # a call's round trip beside its experts
UPLINK = 24e3                                          # a socket's two x16 uplinks, bytes a microsecond
GEMM = 13.3e6                                          # products a microsecond a card: Nano's 6,774 tok/s prompts on three
USABLE = {32: 31.2, 16: 15.2}                          # GiB a card gives (ds41_model.cpp usable_vram)


class Shape:
    def __init__(self, n, lat, ffe, ffd, qh, gh, ih, nb, mqa, bare, dense):
        self.n, self.lat, self.ffe, self.ffd, self.qh, self.gh, self.ih, self.nb = n, lat, ffe, ffd, qh, gh, ih, nb
        self.mqa, self.bare, self.dense = set(mqa), set(bare), set(dense)
        self.expert = 2 * lat * ffe // 32 * 17
        self.head = n * 262144 * Q8
        self.draft = (2 * n * qh * 256 + 2 * n * ffe + 2 * n * n) * Q8   # its experts apart
        self.row_us = ROW_US * (n + lat) / 3840

    def moe(self, b):
        return b not in self.dense and b not in self.bare

    def mixer(self, b):    # bytes the stage's cards divide by heads
        n, h = self.n, self.gh
        return 2 * n * self.qh * 256 * Q8 if b in self.mqa else (n * h * (704 + 64 + 4) + h * 64 * n) * Q8 + 16 * h * 704

    def ffn(self, b):      # and by the width of the dense FFN or the shared expert
        return 2 * self.n * Q8 * (self.ffd if b in self.dense else self.ffe if self.moe(b) else 0)

    def split(self, b):
        return self.mixer(b) + self.ffn(b)

    def copied(self, b):   # bytes every card of the stage holds and reads: K, V and the indexer; the router and the latents
        s = self.n * (640 + self.ih * 128) * Q8 + 4 * self.n * self.ih if b in self.mqa else 0
        return s + (2 * self.n * self.lat * Q8 + 4 * self.n * 512 if self.moe(b) else 0)


FLASH = Shape(5632, 1536, 7168, 22528, 32, 40, 8, 52, (3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48),
              (2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47), (0, 1, 50, 51))
NANO = Shape(3072, 768, 4096, 12288, 16, 24, 4, 40, (3, 7, 12, 17, 22, 27, 32, 36), (2, 6, 11, 16, 21, 26, 31, 35), (0, 1, 38, 39))


def shares(path, spread):
    """a layer's decode picks by expert, `spread` of them even"""
    a = struct.unpack("<%dI" % (40 * 512), open(path, "rb").read(40 * 512 * 4))
    rows = [a[i:i + 512] for i in range(0, len(a), 512)]
    return [[(1 - spread) * x / sum(r) + spread / 512 for x in r] for r in rows if sum(r)]


def by_layer(m, prof):
    moe = [b for b in range(m.nb) if m.moe(b)]
    return {b: prof[i * len(prof) // len(moe)] for i, b in enumerate(moe)} | {"draft": prof[-1]}


def pool_us(m, rows):
    k = m.expert / 18.8e6
    if rows >= 6:
        return k * (260 + 32 * (rows - 6))
    (a, x), (b, y) = next(p for p in zip(POOL, POOL[1:]) if rows <= p[1][0])
    return k * (x + (y - x) * (rows - a) / (b - a))


def heads(m, stage, slices, rows=3):
    """each card's part of the GDP heads: one split for every block of the stage, as the engine keeps it, in whole heads, at most 16 a card (the
    prompt kernels' block). Of the splits that give the cards with wide expert slices fewer, the one whose blocks end first"""
    cards, lo, hi = stage
    nc = len(cards)
    if nc < 4 or m.gh != 40 or min(slices) == max(slices):
        return [1 / nc] * nc   # even; on two cards that is 20 heads, which the prompt kernels do not take yet
    exp, best = 0.9 * 10 * rows * m.expert / EXPERT_BW, None
    for a in range(4, 11):     # the two wide cards' heads, 20 - a the narrow ones'
        h = [(a if x == max(slices) else 20 - a) / 40 for x in slices]
        t = sum(max(g * m.mixer(b) / DENSE_BW + (x * exp if m.moe(b) else 0) for g, x in zip(h, slices, strict=True)) for b in range(lo, hi) if b not in m.mqa)
        if best is None or t < best[0]:
            best = t, h
    return best[1]


def place(m, stages, rank, positions, scratch=1.5, left=1.0):
    """the hottest experts in each stage's room, every expert cut by the cards' free VRAM: (resident sets by layer, each
    stage's count and total, each stage's slices)"""
    res, info, cuts = {}, [], []
    for i, (cards, lo, hi) in enumerate(stages):
        last, nc = i == len(stages) - 1, len(cards)
        kv = positions * 1280 * (len([b for b in range(lo, hi) if b in m.mqa]) + last)   # one copy a stage
        used = sum(m.split(b) + nc * m.copied(b) for b in range(lo, hi)) + kv + nc * (scratch + left) * GIB
        if last:
            used += m.head + m.draft + nc * m.copied(next(b for b in range(m.nb) if m.moe(b) and b in m.mqa))
        room = [USABLE[c] * GIB - used / nc for c in cards]
        n = int(sum(room) // m.expert)
        cuts.append([r / sum(room) for r in room])
        keys = [(rank[b][e], str(b), e, b) for b in [b for b in range(lo, hi) if m.moe(b)] + (["draft"] if last else []) for e in range(512)]
        for _, _, e, b in sorted(keys, key=lambda t: (-t[0], t[1], t[2]))[:n]:
            res.setdefault(b, set()).add(e)
        info.append((min(n, len(keys)), len(keys)))
    return res, info, cuts


def window(m, stages, res, share, rows, cuts=None, seed=1, reps=6):
    """a window of `rows` rows: each stage's milliseconds, the pool's, cold picks and RAM bytes"""
    rng, ms, pool, cold_picks, ram = random.Random(seed), [], 0.0, 0.0, 0.0
    for i, (cards, lo, hi) in enumerate(stages):
        nc, t = len(cards), 0.0
        cut = cuts[i] if cuts else [1 / nc] * nc
        gdp, even = heads(m, stages[i], cut), [1 / nc] * nc
        for b in range(lo, hi):
            base = FIXED[nc][b in m.bare] + (m.ffn(b) / nc + m.copied(b)) / DENSE_BW + (rows - 1) * m.row_us
            mix, hd = m.mixer(b) / DENSE_BW, even if b in m.mqa else gdp
            if not m.moe(b):
                t += base + mix * max(hd)
                continue
            for _ in range(reps):
                cnt = {}
                for _ in range(rows):
                    for e in sorted(range(512), key=lambda e: rng.expovariate(1) / (share[b][e] or 1e-12))[:10]:
                        cnt[e] = cnt.get(e, 0) + 1
                keep = res.get(b, ())
                cold = [c for e, c in cnt.items() if e not in keep]
                cpu = CALL_US + sum(pool_us(m, c) for c in cold) if cold else 0
                hot = (len(cnt) - len(cold)) * m.expert / EXPERT_BW
                card = base + max(h * mix + s * hot for h, s in zip(hd, cut))
                # the CPU starts at the router (some 40 us in) and is waited for before the block's last sum
                t += max(card, 60 + cpu if cold else 0) / reps
                pool += cpu / reps
                cold_picks += sum(cold) / reps
                ram += len(cold) * m.expert / reps
        if i == len(stages) - 1:
            t += m.head / nc / DENSE_BW
        ms.append(t / 1e3)
    return ms, pool / 1e3, cold_picks, ram


def draft_ms(m, nc, vocab=1.0):   # a step of the draft block, with this part of the vocabulary's head
    dense = (2 * m.n * m.qh * 256 + 2 * m.n * m.ffe) * Q8 / nc + 2 * m.n * m.n * Q8
    return (FIXED[nc][0] + (dense + vocab * m.head / nc) / DENSE_BW + 10 * m.expert / nc / EXPERT_BW) / 1e3


def chunk(m, stages, res, share, cuts, rows=4096):
    """a prompt chunk: each stage's seconds. A layer's cold experts go to the CPU (few rows) or over the links (many), both
    ending together; with both stages at work each has half of the pool"""
    out = []
    for (cards, lo, hi), cut in zip(stages, cuts):
        nc, t = len(cards), 0.0
        gdp = heads(m, (cards, lo, hi), cut)
        for b in range(lo, hi):
            hd = [1 / nc] * nc if b in m.mqa else gdp
            each = [(m.ffn(b) / nc + h * m.mixer(b) + m.copied(b)) / Q8 * rows / GEMM for h in hd]
            cold = []
            if m.moe(b):   # residents by the stage's cut, copies evenly
                hot = sum(share[b][e] for e in res.get(b, ()))
                each = [x + 10 * rows * (m.expert / 17 * 32) * (hot * c + (1 - hot) / nc) / GEMM for x, c in zip(each, cut, strict=True)]
                for e in range(512):
                    r = share[b][e] * 10 * rows
                    if e not in res.get(b, ()) and r > 0:
                        cold.append(r)
            cold.sort()
            cpu = copy = 0.0
            i, j = 0, len(cold) - 1
            while i <= j:
                p = min(1.0, cold[i])   # an expert few rows want may have none
                a, c = cpu + 2 * p * pool_us(m, max(1.0, cold[i])), copy + min(1.0, cold[j]) * m.expert / UPLINK
                if a <= c:
                    cpu, i = a, i + 1
                else:
                    copy, j = c, j - 1
            t += max(*each, cpu, copy)
        out.append(t / 1e6)
    return out


def check(path):
    m, share = NANO, by_layer(NANO, shares(path, 0.0))
    full = {b: range(512) for b in range(40)} | {"draft": range(512)}
    print("fit, on Nano with every expert in VRAM:")
    print("  2 cards, one row: %.2f ms (measured 7.45)" % window(m, [([16] * 2, 0, 40)], full, share, 1)[0][0])
    for rows, drafts, want in ((2, 1.1, "5.71 + 4.03"), (4, 2.0, "7.65 + 6.28 at 4.5 rows")):
        s = [([16] * 4, 0, 30), ([16] * 2, 30, 40)]
        w = window(m, s, full, share, rows)[0]
        print("  4 + 2 cards, %d rows: %.2f + %.2f ms, %.1f drafts in the second (measured %s)" % (rows, w[0], w[1] + drafts * draft_ms(m, 2), drafts, want))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/expert-routes-nano.bin"
    check(path)
    m = FLASH
    print("\nFlash: an expert %.1f MB, all of them %.1f GB, a row's 360 picks %.2f GB" % (m.expert / 1e6, 36 * 512 * m.expert / 1e9, 360 * m.expert / 1e9))
    rank = by_layer(m, shares(path, 0.0))
    seen, even = by_layer(m, shares(path, 0.1)), by_layer(m, [[1 / 512] * 512] * 28)
    a = [32, 32, 16, 16]
    for name, stages in (("six cards, 4 + 2, cut at 36", [(a, 0, 36), ([16, 16], 36, 52)]), ("eight cards, 4 + 4, cut at 26", [(a, 0, 26), (a, 26, 52)])):
        res, info, cuts = place(m, stages, rank, 393216)
        print("\n%s: experts in VRAM %s of %d, %.0f%%; %.0f GB in RAM" % (name, " + ".join(str(n) for n, _ in info), sum(k for _, k in info),
              100 * sum(n for n, _ in info) / sum(k for _, k in info), sum(k - n for n, k in info) * m.expert / 1e9))
        for st, cut in zip(stages, cuts, strict=True):
            print("  a stage's cards: %s of every expert, GDP heads %s" % (
                " ".join("%.0f%%" % (100 * x) for x in cut), " ".join("%.0f" % (m.gh * x) for x in heads(m, st, cut))))
        for label, share in (("Nano's routing", seen), ("even routing", even)):
            best = {}
            for spec in range(0, 6):
                w, pool, cold, ram = window(m, stages, res, share, spec + 1, cuts)
                rnd = sum(w) + spec * draft_ms(m, len(stages[-1][0]), 1 / 8) + 1.0
                for kind, p in (("code", 0.74), ("prose", 0.4)):   # a draft's chance: Nano's Polyglot run; jesdga95/basalt #3503 on Flash
                    rate = sum(p ** k for k in range(spec + 1)) / rnd * 1e3
                    if rate > best.get(kind, (0,))[0]:
                        best[kind] = (rate, spec, rnd)
                if spec in (0, 3):
                    print("  %s, %d row%s: %.1f + %.1f ms, the pool busy %.1f; %.0f%% of picks cold, %.2f GB of RAM a row" % (
                        label, spec + 1, "s" if spec else "", w[0], w[1], pool, 100 * cold / 360 / (spec + 1), ram / 1e9 / (spec + 1)))
            print("  %s, one stream: %s" % (label, ", ".join("%s %.0f tok/s (%d drafts, a round %.1f ms)" % ((k,) + v) for k, v in best.items())))
            c = chunk(m, stages, res, share, cuts)
            print("  %s, prompts: %.2f + %.2f s a chunk of 4,096: %.0f tok/s for one chunk, %.0f for a long prompt" % (
                label, c[0], c[1], 4096 / sum(c), 4096 / max(c)))


if __name__ == "__main__":
    main()
