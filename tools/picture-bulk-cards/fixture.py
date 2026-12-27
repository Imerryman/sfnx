"""Install a deterministic CPU stand-in for the picture bulk card script."""
import sys
from pathlib import Path

COMMANDS = r"""
    if verb == "VPMODE":
        width, fault, resume = map(int, args)
        say("VPMODE OK")
        continue
    if verb == "VPDECOY":
        say("VPDECOY OK")
        continue
    if verb == "VPREAD":
        stop_read, wire, *words = args
        reused = pos
        ids = list(map(int, words[-1].split(",")))
        picture_rows = ids.count(129264)
        if picture_rows and not width:
            print(f"PICTURE_BULK_PROOF rows={picture_rows} beside=0 fault={fault}", file=sys.stderr, flush=True)
        pos, read_to = (4096, len(ids) - 1) if int(stop_read) else (len(ids) - 1, 0)
        say(f"VPREAD {reused} {pos} {read_to} 250")
        continue
    if verb == "VPSTATE":
        name, first = args
        assert read_to == 0 and 0 < pos - int(first) <= 256
        out = Path(os.environ["SFNX_PROOF_DIR"])
        (out / f"{name}.win").write_bytes((bytes([25]) * 512 + bytes(32)) * 4)
        (out / f"{name}.cmp").write_bytes((bytes([25]) * 256 + bytes([25]) * 32) * 2)
        (out / f"{name}.key").write_bytes((bytes([25]) * 64 + bytes([127]) * 4) * 2)
        say("VPSTATE OK")
        continue
    if verb == "VPSCORE":
        import numpy as np
        name, n, wire = args
        n = int(n)
        force = [int(x) for x in wire.split(",")][1:]
        answer = tok.encode("Red. The square is red. " + "The picture shows a square. " * 20,
                            parse_special=False)[:n]
        out = Path(os.environ["SFNX_PROOF_DIR"])
        bump = 2.0 if fault else {16: 0.0, 11: .04, 7: -.02, 0: .01}[width]
        with (out / f"{name}.f32").open("wb") as scores:
            for token in force + answer:
                row = np.zeros(129280, dtype="<f4")
                row[token] = 8.0
                row[123] += 9.0 + bump
                scores.write(row.tobytes())
        say(f"VPSCORE {name} {len(force)}" + "".join(f" {token}" for token in answer))
        continue
"""

if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:])
    text = source.read_text().replace("mode = 0\n", "mode = 0\nwidth, fault, resume = 16, 0, 0\n", 1)
    text = text.replace("from threading import Lock, Thread", "from threading import Event, Lock, Thread")
    text = text.replace("threads = []", "threads = []\nall_seven = Event()")
    text = text.replace("    sleep(.18)", "    if not all_seven.wait(5):\n        raise RuntimeError('missing writer')\n    sleep(.10 if pictured else .02)")
    text = text.replace('        if verb in ("VDMODE", "VDRESET"):', '        if verb in ("VDMODE", "VDRESET"):\n            all_seven.clear()')
    text = text.replace('n = 968 if "screenshot" in source else 194', 'n = 968 if any(x in source for x in ("screenshot", "other")) else 992 if "plan" in source else 194')
    text = text.replace('    if verb == "SCORE":', COMMANDS + '\n    if verb == "SCORE":')
    text = text.replace('("blue. " if wrong else "red right 42. ")', '("blue. " if wrong else "red right 42 C4 17. ")')
    text = text.replace('        picture = verb.endswith("I")', '''        picture = verb.endswith("I")
        if picture and not width:
            print(f"PICTURE_BULK_PROOF rows={prompt.count(129264)} beside={6 if batch else 0} fault={fault}",
                  file=sys.stderr, flush=True)
        if picture and batch:
            print(f"PICTURE_BULK_PROMPT slot={args[0]} ms=890.0", file=sys.stderr, flush=True)
            all_seven.set()
''')
    dest.write_text(text)
    dest.chmod(0o755)
