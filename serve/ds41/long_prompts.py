"""Long prompts with facts to find again: this repo's own sources and documents, with seven codes hidden at known depths and a question at
the end that asks for all of them. l_NAME.bin for the lab, l_NAME.json the answers; `check` reads them out of a lab's log.

    .venv/bin/python serve/ds41/long_prompts.py make OUT_DIR 16k 64k 128k        (needs the regex package)
    .venv/bin/python serve/ds41/long_prompts.py check OUT_DIR LAB.log            (a log with FNX_BDECODE_IDS=1)

A reader that lost part of the text misses the codes that were in it: which are missing says where."""
import json, random, re, struct, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "front/vendor"))
from strata_tokenizer import Tokenizer

d = R / "data/tokenizer-ds41"
vocab = json.loads((d / "vocab.json").read_text())
tokens = [None] * len(vocab)
for t, i in vocab.items(): tokens[i] = t
merges = [l for l in (d / "merges.txt").read_text().split("\n") if l and not l.startswith("#version")]
tok = Tokenizer(tokens, merges, json.loads((d / "token_type.json").read_text()), pre=json.loads((d / "tokenizer.json").read_text())["pre"])
SIZES = {"8k": 8000, "16k": 15800, "32k": 32000, "64k": 64000, "128k": 129000, "256k": 258000}
DEPTHS = (0.02, 0.15, 0.33, 0.5, 0.68, 0.85, 0.97)
STATIONS = ("Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Hazel")


def make(out, names):
    out.mkdir(parents=True, exist_ok=True)
    files = sorted([*R.glob("docs/*.md"), *R.glob("src/*.cu"), *R.glob("src/*.cpp"), *R.glob("src/*.cuh"), *R.glob("src/*.hpp")], key=lambda p: (p.stat().st_size % 97, p.name))
    for name in names:
        want, rng = SIZES[name], random.Random(name)
        head = tok.encode("<｜begin▁of▁sentence｜><｜User｜>Read these files. Notes about pump stations are scattered through them; you will be asked about the notes.\n\n", parse_special=True)
        tail = tok.encode("\n\nList the maintenance code of every pump station that the notes in the files mention, one line each, in the form `Station: code`, and nothing else.<｜Assistant｜></think>", parse_special=True)
        codes = {s: str(rng.randrange(10000, 99999)) for s in STATIONS}
        order = rng.sample(STATIONS, len(STATIONS))
        body, room = [], want - len(head) - len(tail) - 40 * len(STATIONS)
        for f in files:
            if len(body) >= room: break
            body += tok.encode(f"\n==== {f.relative_to(R)}\n" + f.read_text(errors="replace"), parse_special=False)
        body = body[:room]
        for depth, s in sorted(zip(DEPTHS, order), reverse=True):   # from the back, so the places in front stay
            at = int(depth * len(body))
            body[at:at] = tok.encode(f"\n(Note: the maintenance code of pump station {s} is {codes[s]}.)\n", parse_special=False)
        ids = head + body + tail
        (out / f"l_{name}.bin").write_bytes(struct.pack("<I6sIq", 6, b"tokens", 1, len(ids)) + struct.pack(f"<{len(ids)}f", *ids))
        text = tok.decode(ids).split("<｜User｜>", 1)[1].rsplit("<｜Assistant｜>", 1)[0]   # as a client sends it
        (out / f"l_{name}.json").write_text(json.dumps({"ids": len(ids), "codes": {s: [codes[s], depth] for depth, s in zip(DEPTHS, order)}, "text": text}))
        print(name, len(ids), "ids", codes)


def check(out, log):
    text = Path(log).read_text(errors="replace")
    for m in re.finditer(r"lanes_decode (\S*l_(\w+)\.bin) \(1 lanes\): prompts read in ([\d.]+) s;[^\n]*", text):
        if not (out / f"l_{m[2]}.json").exists(): continue   # (another long prompt)
        want = json.loads((out / f"l_{m[2]}.json").read_text())
        ids = re.compile(r"lanes_decode ids lane=0:([ \d]+)").search(text, m.start())
        said = tok.decode([int(i) for i in ids[1].split()]) if ids else ""
        found = {s: f"{code}" in said and re.search(rf"{s}\W+{code}", said) is not None for s, (code, _) in want["codes"].items()}
        print(f"{m[2]}: {want['ids']} tokens read in {m[3]} s, {want['ids'] / float(m[3]):.0f} a second; codes found {sum(found.values())} of {len(found)}"
              + "".join(f"; {s} at {want['codes'][s][1]:.0%} missing" for s, ok in found.items() if not ok))


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("make", "check"): raise SystemExit(__doc__)
    make(Path(sys.argv[2]), sys.argv[3:]) if sys.argv[1] == "make" else check(Path(sys.argv[2]), sys.argv[3])
