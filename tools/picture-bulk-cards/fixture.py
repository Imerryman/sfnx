"""Install the CPU stand-in for the retest's existing proof commands."""
import sys
from pathlib import Path

COMMANDS = r"""
    if verb == "VPMODE":
        width, fault, resume = map(int, args)
        say("VPMODE OK")
        continue
    if verb == "VPDECOY":
        decoy = args[-2]
        say("VPDECOY OK")
        continue
    if verb == "VPMOVE":
        moved = 1
        say("VPMOVE 8 4 4")
        continue
    if verb == "VPREAD":
        stop, _, *words = args
        ids = list(map(int, words[-1].split(",")))
        image_at = ids.index(129264)
        if int(stop):
            assert image_at == 8192 and resume and width == 16
            stopped_prompt = words
            pos, read_to = 4096, image_at
            say(f"VPREAD 0 {pos} {read_to} 250")
            continue
        reused = pos
        if read_to:
            assert words == stopped_prompt, "stopped and resumed prompts differ"
            print(f"ds41 bulk: {image_at-pos} rows at {pos} in 1 chunks, 30 ms", file=sys.stderr, flush=True)
        if not width:
            assert not resume
            if fault == 3:
                assert decoy != words[-2]
            print(f"PICTURE_BULK_PROOF rows={ids.count(129264)} beside=0 fault={fault}", file=sys.stderr, flush=True)
        pos, read_to = len(ids) - 1, 0
        say(f"VPREAD {reused} {pos} {read_to} 250")
        continue
    if verb == "VPSTATE":
        name, first = args
        first = int(first)
        assert read_to == 0 and pos - first == 256
        out = Path(os.environ["SFNX_PROOF_DIR"])
        extra = 2 if moved else 1 if name.endswith("resumed") else 0
        if Path("proof/bad-state").exists() and name.endswith("resumed"):
            layer_zero = 1
        else:
            layer_zero = 0
        win = lambda n: bytes([25 + n]) * 512 + bytes(32)
        (out / f"{name}.win").write_bytes(win(layer_zero) * 256 + win(extra) * (39 * 256))
        packed = sum(pos // ratio - first // ratio for ratio in (2, 2, 2, 1))
        (out / f"{name}.cmp").write_bytes((bytes([25]) * 256 + bytes([25 + extra]) * 32) * packed)
        (out / f"{name}.key").write_bytes((bytes([25]) * 64 + bytes([127 + extra]) * 4) * packed)
        say("VPSTATE OK")
        continue
    if verb == "VPSCORE":
        import numpy as np
        name, n, wire = args
        force = [int(x) for x in wire.split(",")][1:]
        assert int(n) == 0
        assert len(force) == (100 if resume else 192)
        out = Path(os.environ["SFNX_PROOF_DIR"])
        bumps = {1: .041, 2: .8, 3: 1.4}
        if Path("proof/missing-bias").exists():
            bumps[1] = .04
        if resume:
            bump = .07 if moved else .01 if name.endswith("resumed") else 0.
        else:
            bump = bumps[fault] if fault else .06 if moved else .04 if not width else 0.
        with (out / f"{name}.f32").open("wb") as scores:
            for token in force:
                row = np.zeros(129280, dtype="<f4")
                row[token] = 8.0
                row[123] += 9.0 + bump
                scores.write(row.tobytes())
        say(f"VPSCORE {name} {len(force)}")
        continue
"""

if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:])
    text = source.read_text().replace("mode = 0\n", "mode = 0\nwidth, fault, resume, moved = 16, 0, 0, 0\n", 1)
    text = text.replace('n = 968 if "screenshot" in source else 194', 'n = 194')
    text = text.replace('    if verb == "SCORE":', COMMANDS + '\n    if verb == "SCORE":')
    text = text.replace('say("VDPLAN 999")', 'say(f"VDPLAN {999 + moved}")')
    dest.write_text(text)
    dest.chmod(0o755)
