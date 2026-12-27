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
    if verb == "VPMOVE":
        moved = 1
        say("VPMOVE 8 4 4")
        continue
    if verb == "VPREAD":
        read_mode, wire, *words = args
        read_mode = int(read_mode)
        reused = pos
        ids = list(map(int, words[-1].split(",")))
        picture_rows = ids.count(129264)
        if picture_rows and not width:
            print(f"PICTURE_BULK_PROOF rows={picture_rows} beside=0 fault={fault}", file=sys.stderr, flush=True)
        if read_to and resume:
            print(f"ds41 bulk: 32 rows at {pos} in 1 chunks, 10 ms", file=sys.stderr, flush=True)
        if not picture_rows and len(ids) > 968 and read_mode == 0:
            print(f"ds41 bulk: {len(ids)-1} rows at 0 in 1 chunks, 100 ms", file=sys.stderr, flush=True)
        pos, read_to = (4096, len(ids) - 1) if read_mode == 1 else (len(ids) - 1, 0)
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
        assert n == 0, "the continuation must be teacher-forced"
        # Every window width gives the same rows at a fixed residency.
        # The text bulk control sets a positive budget, and a real
        # placement change is a different source of rounding noise.
        bump = 2.0 if fault else .03 if moved else .04 if name.endswith("text-bulk") else .01 if not width else 0.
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
    text = source.read_text().replace("mode = 0\n", "mode = 0\nwidth, fault, resume, moved = 16, 0, 0, 0\n", 1)
    text = text.replace("from threading import Lock, Thread", "from threading import Event, Lock, Thread")
    text = text.replace("threads = []", "threads = []\nall_seven = Event()")
    text = text.replace("    sleep(.18)", "    if not all_seven.wait(5):\n        raise RuntimeError('missing writer')\n    sleep(.10 if lane == 6 else .02)")
    text = text.replace('        if verb in ("VDMODE", "VDRESET"):', '        if verb in ("VDMODE", "VDRESET"):\n            all_seven.clear()')
    text = text.replace('n = 968 if "screenshot" in source else 194', 'n = 968 if any(x in source for x in ("screenshot", "other")) else 992 if "plan" in source else 194')
    text = text.replace('    if verb == "SCORE":', COMMANDS + '\n    if verb == "SCORE":')
    text = text.replace('say("VDPLAN 999")', 'say(f"VDPLAN {999 + moved}")')
    text = text.replace('("blue. " if wrong else "red right 42. ")',
                        '("97. " if batch and int(args[0]) == 5 else "blue. " if wrong else "red right 42 C4 17. ")')
    text = text.replace('        words = (marker[-1]', '''        wrong = picture and not batch and Path("proof", "bad-windows" if width else "bad-bulk").exists()
        if picture and Path("proof/engine-exit").exists():
            sys.exit(84)
        if batch:
            assert n == 400, "mixed writers need the full overlap budget"
        words = (marker[-1]''')
    text = text.replace('        picture = verb.endswith("I")', '''        picture = verb.endswith("I")
        if picture and not width:
            print(f"PICTURE_BULK_PROOF rows={prompt.count(129264)} beside={6 if batch else 0} fault={fault}",
                  file=sys.stderr, flush=True)
        if picture and batch:
            assert ("other.sve" in args[-2]) == (int(args[0]) == 5), "mixed picture used the wrong row record"
            print(f"PICTURE_BULK_PROMPT slot={args[0]} ms=890.0", file=sys.stderr, flush=True)
            if int(args[0]) == 6:
                all_seven.set()
''')
    dest.write_text(text)
    dest.chmod(0o755)
