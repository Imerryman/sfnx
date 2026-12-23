#!/usr/bin/env python3
"""ceiling_order.py LAYOUT.txt ROUTES.bin > ORDER: the experts of a file in the order a load would take them onto the cards, with their bytes, for
FNX_DS41_CEILING=ORDER (src/ds41_ceiling.hpp). LAYOUT: data/ds41-layout/*.txt; ROUTES: FNX_EXPERT_ROUTES' tallies. The order is pool_rank's (src/ds41_tier.cu,
tier::price): the smoothed share of a layer's picks a byte, then the lower layer, then the lower expert."""
import struct
import sys

NL, NEXP, SMOOTH = 40, 384, 0.1
BLOCK = {"MXFP4": (32, 17), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ2_S": (256, 82), "IQ3_XXS": (256, 98), "IQ3_S": (256, 110)}

layout, routes = sys.argv[1:]
size = [0] * NL
for line in open(layout):
    w = line.split()
    if w[:1] != ["t"] or "_exps." not in w[1]: continue
    values, (block, n) = int(w[3]) * int(w[4]), BLOCK[w[2]]
    size[int(w[1].split(".")[1])] += values // block * n
raw = open(routes, "rb").read()
if len(raw) != 8 * NL * NEXP or min(size) <= 0: sys.exit("ceiling_order.py: not a profile of 40 x 384 experts, or a layer without experts")
count = struct.unpack(f"<{2 * NL * NEXP}I", raw)
order = []
for l in range(NL):
    c = count[l * NEXP:(l + 1) * NEXP]
    total = float(sum(c))
    order += [(-(((1 - SMOOTH) * (x / total if total else 1 / NEXP) + SMOOTH / NEXP) / size[l]), l, e) for e, x in enumerate(c)]
for _, l, e in sorted(order): print(l, e, size[l])
