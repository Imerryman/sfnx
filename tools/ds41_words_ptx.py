#!/usr/bin/env python3
"""ds41_words_ptx.py FILE.ptx...: are the words between a stage's cards what src/ds41_words.cuh counts on, in the code that nvcc made of it?

Every volatile store of the kernels that send or take words has to be one 64-bit operation (PTX: naturally aligned, or undefined; two of them on one word are single-copy atomic, 8.10.3), and
every volatile load one too; 32 bits have only the error word, the barrier's count and the numbers that hand a request to the CPU and its answer back. (That answer itself, in k_answer_halves, is
read 16 bytes at a time behind the acquire of its number.)

Each hand-over needs its own release and its own acquire: of 64 bits, at system scope, behind which the source has put its site (ds41_words.cuh, Site). A kernel has to have both at each of its
sites, the acquire on the first look at the word and on every later one, so what a hand-over has lost is not made up for by another's. The .ptx: the command that made the object file, with -ptx in place of -c (make -n shows it). Exit 1 if anything is
otherwise, or a kernel is missing."""
import collections
import re
import sys

SITES = {"1": "a sum", "2": "a boundary's first z^2", "3": "the streams", "4": "a turn", "5": "the request to the CPU"}
# kernel (its mangled name): the sites it needs; None: only some of its kinds have words
KERNELS = {r"5pairsILi[24]E": "14", r"5quadsILi[24]E": "14", r"7k_shareILi[24]ELi0E": "24", r"7k_shareILi[24]ELi1E": "245", r"7k_shareILi[24]ELi2E": "245", r"11k_share_sumILi[24]ELb[01]E": "14", r"15k_share_streamsILi[24]E": "34", r"13k_share_mixes": "",
           r"12k_pick_share": "4", r"13k_engram_send": "4", r"15k_answer_halves": "4", r"8k_engramILb1E": "", r"12k_dense_rows": None}
OPS = re.compile(r"^\s*(?:@!?%\w+\s+)?((?:ld|st)\.(?:volatile|release|acquire|relaxed)[\w.]*)\s[^;\n]*;(?:[ \t]*//[ \t]*site (\d+)( again)?)?", re.MULTILINE)
HAND = re.compile(r"(st\.release|ld\.acquire)\.sys(\.global)?\.[bu]64")


def main(files):
    found, wrong = {}, []
    for f in files:
        text = open(f, errors="replace").read()
        for m in re.finditer(r"^\s*(?:\.visible |\.weak |\.global )*\.entry\s+(\w+)\s*\(", text, re.MULTILINE):
            kind = next((k for k in KERNELS if re.search(k, m[1])), None)
            if kind: found.setdefault(kind, {})[m[1]] = OPS.findall(text[m.end():text.find("\n}", m.end())])
    for kind, sites in KERNELS.items():
        if kind not in found: wrong.append(f"no kernel {kind}")
        for name, ops in sorted(found.get(kind, {}).items()):
            short = re.search(r"(?:k_\w+?|pairs|quads)(?=E|I|N|P)(?:I(?:L[ib]\d+E)+)?", name[name.find(re.search(kind, name)[0]):])[0]
            at = collections.Counter((o + (f" (site {s}{again})" if s else "")) for o, s, again in ops)
            if ops: print(f"  {short:34s} " + ", ".join(f"{o} {n}" for o, n in sorted(at.items())))
            for op, site, _ in ops:
                if "k_answer_halves" in name and re.fullmatch(r"ld\.volatile(\.global)?\.v4\.[bf]32", op): continue
                bits = re.search(r"\.[busf](\d+)$", op)
                if ".v2" in op or ".v4" in op or not bits: wrong.append(f"{short}: {op} is not one word")
                elif bits[1] != "64" and not re.fullmatch(r"ld\.volatile(\.global)?\.[bus]32|st\.release\.sys\.u32|ld\.acquire\.sys\.u32", op): wrong.append(f"{short}: {op} is not a whole word")
                if bool(HAND.fullmatch(op)) != (site in SITES): wrong.append(f"{short}: {op} at site {site or 'none'}")
            for s in sites or "":
                for way, again in (("st.release", ""), ("ld.acquire", ""), ("ld.acquire", " again")):
                    if not any(site == s and a == again and HAND.fullmatch(op) and op.startswith(way) for op, site, a in ops):
                        wrong.append(f"{short}: no {way}.sys for {SITES[s]}{' on a later look' if again else ''}")
            if sites is not None and not any("64" in o for o, _, _ in ops): wrong.append(f"{short}: has no word at all")
    for w in dict.fromkeys(wrong): print("NOT AS IT SHOULD BE:", w)
    print(f"{sum(map(len, found.values()))} kernels with words, {sum(len(o) for k in found.values() for o in k.values())} operations on them: "
          f"{'NOT as they should be' if wrong else 'each one whole word, and every hand-over with its release and its acquire'}")
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
