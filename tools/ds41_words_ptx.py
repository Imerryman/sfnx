#!/usr/bin/env python3
"""ds41_words_ptx.py FILE.ptx...: are the words between a stage's cards what src/ds41_words.cuh counts on, in the code that nvcc made of it?

Every volatile store of the kernels that send or take words has to be one 64-bit operation (PTX: naturally aligned, or undefined; two of them on one word are single-copy atomic, 8.10.3), and
every volatile load one too; 32 bits have only the error word, the barrier's count and the number that hands a request to the CPU. A witness and a turn have to be a release store and an acquire load of 64 bits at system scope, and each kernel that needs them
has to have them. The .ptx: the command that made the object file, with -ptx in place of -c (make -n shows it). Exit 1 if anything is otherwise, or a kernel is missing."""
import collections
import re
import sys

# kernel: True: it releases and acquires (a witness of its own, or its turns); None: it has words, and neither; "some": so have some of its kinds
KERNELS = {r"5pairsILi[24]E": True, r"7k_shareILi[24]ELi[01]E": True, r"11k_share_sumILi[24]ELb[01]E": True, r"15k_share_streamsILi[24]E": True, r"13k_share_mixes": None,
           r"12k_pick_share": True, r"13k_engram_send": True, r"8k_engramILb1E": None, r"k_dense_rows": "some"}
OPS = re.compile(r"^\s*(?:@!?%\w+\s+)?((?:ld|st)\.(?:volatile|release|acquire|relaxed)[\w.]*)\s", re.MULTILINE)


def main(files):
    found, wrong = {}, []
    for f in files:
        text = open(f, errors="replace").read()
        for m in re.finditer(r"^\s*(?:\.visible |\.weak |\.global )*\.entry\s+(\w+)\s*\(", text, re.MULTILINE):
            kind = next((k for k in KERNELS if re.search(k, m[1])), None)
            if not kind: continue
            end = text.find("\n}", m.end())
            found.setdefault(kind, {})[m[1]] = collections.Counter(OPS.findall(text[m.end():end]))
    for kind, wants in KERNELS.items():
        if kind not in found: wrong.append(f"no kernel {kind}")
        for name, ops in sorted(found.get(kind, {}).items()):
            if ops: print(f"  {name[:70]:70s} " + "  ".join(f"{o} {n}" for o, n in sorted(ops.items())))
            for op in ops:
                bits = re.search(r"\.[busf](\d+)$", op)
                if ".v2" in op or ".v4" in op or not bits: wrong.append(f"{name}: {op} is not one word")
                elif bits[1] != "64" and not re.fullmatch(r"ld\.volatile(\.global)?\.[bus]32|st\.release\.sys\.u32", op): wrong.append(f"{name}: {op} is not a whole word")
            if wants is True and not any(re.fullmatch(r"st\.release\.sys(\.global)?\.[bu]64", o) for o in ops): wrong.append(f"{name}: releases nothing")
            if wants is True and not any(re.fullmatch(r"ld\.acquire\.sys(\.global)?\.[bu]64", o) for o in ops): wrong.append(f"{name}: acquires nothing")
            if wants != "some" and not any("64" in o for o in ops): wrong.append(f"{name}: has no word at all")
    for w in wrong: print("NOT AS IT SHOULD BE:", w)
    print(f"{sum(map(len, found.values()))} kernels with words, {sum(sum(o.values()) for k in found.values() for o in k.values())} operations on them: {'NOT as they should be' if wrong else 'each one whole word'}")
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
