#!/usr/bin/env python3
"""Reject host instructions above the card host's Broadwell ISA in shipped ELF code."""

import argparse
import hashlib
import json
from pathlib import Path

from elftools.elf.elffile import ELFFile
from iced_x86 import CpuidFeature, Decoder, Mnemonic

# AVX2 and the other userspace extensions available on the deployment CPU.
BROADWELL = set("""
    INTEL8086 INTEL186 INTEL286 INTEL386 INTEL486 X64 CPUID CMOV CX8 CMPXCHG16B
    FPU FPU287 FPU387 FXSR MMX SSE SSE2 SSE3 SSSE3 SSE4_1 SSE4_2 MULTIBYTENOP PAUSE
    AVX AVX2 BMI1 BMI2 FMA F16C LZCNT POPCNT MOVBE AES PCLMULQDQ
    CLFSH FSGSBASE PREFETCHW RDRAND RDSEED TSC RDTSCP RDPMC SYSCALL XSAVE XSAVEOPT
""".split())
FEATURES = {value: name for name, value in vars(CpuidFeature).items() if type(value) is int}
ALLOWED = {getattr(CpuidFeature, name) for name in BROADWELL}


def file_features(file):
    elf = ELFFile(file)
    if elf["e_machine"] != "EM_X86_64":
        raise ValueError(f"{file.name}: unexpected host ELF target {elf['e_machine']}")
    found = {}
    for section in elf.iter_sections():
        if not section["sh_flags"] & 4 or section["sh_type"] != "SHT_PROGBITS":
            continue
        for instruction in Decoder(64, section.data(), ip=section["sh_addr"]):
            # CET landing pads decode as backward-compatible NOPs without CET.
            if instruction.mnemonic in (Mnemonic.ENDBR32, Mnemonic.ENDBR64):
                continue
            for feature in instruction.cpuid_features():
                if feature not in ALLOWED:
                    found.setdefault(FEATURES[feature], (instruction.ip, str(instruction)))
    return found


def scan(root, exceptions):
    failures = 0
    seen = set()
    elf_count = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        actual = path.resolve()
        if not actual.is_relative_to(root):
            raise ValueError(f"ELF audit cannot follow file outside the bundle: {path}")
        if actual in seen:
            continue
        with actual.open("rb") as file:
            if file.read(4) != b"\x7fELF":
                continue
            file.seek(0)
            features = file_features(file)
        seen.add(actual)
        elf_count += 1
        relative = actual.relative_to(root).as_posix()
        if not features:
            print(f"PASS ISA {relative}")
            continue
        entry = exceptions.get(relative)
        if entry and features.keys() <= set(entry["features"]):
            with actual.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() == entry["sha256"]:
                    print(f"EXCEPTION ISA {relative}: {', '.join(sorted(features))}; {entry['reason']}")
                    continue
        failures += 1
        detail = ", ".join(f"{feature} at {offset:#x} ({insn})" for feature, (offset, insn) in sorted(features.items()))
        print(f"FAIL ISA {relative}: {detail}")
    if not elf_count:
        raise ValueError(f"no ELF files in {root}")
    print(f"ISA audit scanned {elf_count} host ELF files, {failures} rejected")
    return failures != 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--exceptions", type=Path)
    args = parser.parse_args()
    exceptions = json.loads(args.exceptions.read_text()) if args.exceptions else {}
    return scan(args.root.resolve(strict=True), exceptions)


if __name__ == "__main__":
    raise SystemExit(main())
