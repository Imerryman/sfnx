"""interleave.py COMMAND ...: runs it with its memory spread over both sockets (set_mempolicy, needs CAP_SYS_NICE in a container)"""
import ctypes, os, sys

both = ctypes.c_ulong(3)
if ctypes.CDLL(None, use_errno=True).syscall(238, 3, ctypes.byref(both), 64):   # x86-64: set_mempolicy(MPOL_INTERLEAVE, nodes 0 and 1)
    print("interleave: not set, errno", ctypes.get_errno(), file=sys.stderr)
os.execvp(sys.argv[1], sys.argv[1:])
