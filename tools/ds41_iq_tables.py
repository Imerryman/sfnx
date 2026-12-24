"""ds41_iq_tables.py GGML-COMMON.H > src/ds41_iq_tables.hpp: ggml's grids of the i-quants (MIT, its notice in NOTICE) as src/ds41_iq.cuh
looks them up, one word where ggml has eight bytes or four. bin/ds41_iq_test holds every entry to ggml's own tables."""
import re, sys

text = open(sys.argv[1]).read()


def table(name):
    m = re.search(r"GGML_TABLE_BEGIN\(\w+, " + name + r", \w+\)(.*?)GGML_TABLE_END", text, re.S)
    return [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\b\d+\b", re.sub(r"//.*", "", m[1]))]


def bytes_of(v, n):
    return [v >> 8 * i & 255 for i in range(n)]


two = {8: 0, 25: 1, 43: 2}                                   # the 2-bit grids' values
three = {4: 0, 12: 1, 20: 2, 28: 3, 36: 4, 44: 5, 52: 6, 62: 7}   # IQ3_XXS's


def nibbles(codes):
    return sum(c << 4 * i for i, c in enumerate(codes))


out = {
    "IQ_E_XXS": [nibbles([2 * two[b] for b in bytes_of(v, 8)]) for v in table("iq2xxs_grid")],
    "IQ_E_XS": [nibbles([2 * two[b] for b in bytes_of(v, 8)]) for v in table("iq2xs_grid")],
    "IQ_E_S": [nibbles([2 * two[b] for b in bytes_of(v, 8)]) for v in table("iq2s_grid")],
    "IQ_G3_XXS": [v for v in table("iq3xxs_grid")],
    "IQ_K3_S": [nibbles([(b - 1) // 2 | 8 for b in bytes_of(v, 4)]) for v in table("iq3s_grid")],
}
assert [len(v) for v in out.values()] == [256, 512, 1024, 256, 512]
assert all(b in three for v in out["IQ_G3_XXS"] for b in bytes_of(v, 4))
assert all(b % 2 == 1 and b < 16 for v in table("iq3s_grid") for b in bytes_of(v, 4))
print("""// Made by tools/ds41_iq_tables.py from ggml-common.h (llama.cpp, MIT: see NOTICE); src/ds41_iq.cuh says what each word is. Not edited by hand.
#pragma once
#include <cstdint>
namespace fnx::ds41 {""")
for name, v in out.items():
    wide = 4 if name == "IQ_K3_S" else 8
    print(f"static constexpr {'uint16_t' if name == 'IQ_K3_S' else 'uint32_t'} {name}[{len(v)}] = {{")
    for i in range(0, len(v), 12):
        print("    " + ", ".join(f"0x{x:0{wide}x}" for x in v[i:i + 12]) + ",")
    print("};")
print("}  // namespace fnx::ds41")
