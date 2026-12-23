#!/usr/bin/env python3
"""uncache.py [--drop] PATH...: how much of these files lies in the box's file cache, and with --drop gives that memory back (posix_fadvise DONTNEED: clean pages nobody has mapped; no file is touched, no root needed)."""
import ctypes, mmap, os, sys
from pathlib import Path
libc = ctypes.CDLL(None, use_errno=True); libc.mmap.restype = ctypes.c_void_p; libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]; libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
def cached(fd, n):
    a = libc.mmap(None, n, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    if a in (None, ctypes.c_void_p(-1).value): return -1
    v = (ctypes.c_ubyte * ((n + 4095) // 4096))(); r = libc.mincore(a, n, v); libc.munmap(a, n)
    return -1 if r else bytes(v).translate(None, bytes(range(0, 256, 2))).__len__() * 4096
drop, paths = "--drop" in sys.argv, [Path(p) for p in sys.argv[1:] if p != "--drop"]
files = [f for p in paths for f in ([p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file() and x.stat().st_size > 1 << 28))]
total = 0
for f in files:
    fd = os.open(f, os.O_RDONLY); n = os.fstat(fd).st_size; c = cached(fd, n)
    if drop and c > 0: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    after = cached(fd, n) if drop else c; os.close(fd); total += c - after if drop else c
    if c > 1e8: print(f"{c / 1e9:7.1f} GB{f' -> {after / 1e9:.1f}' if drop else ''}  of {n / 1e9:6.1f}  {f}")
print(f"{'given back' if drop else 'in the cache'}: {total / 1e9:.1f} GB")
