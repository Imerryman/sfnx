"""A draft vocabulary (sfnx --draft-vocab) by use: the tokens the draft layer may propose, int32 ids in ascending order.

    draft_vocab.py OUT SIZE [--keep LIST.bin] SOURCE[:WEIGHT]...

A token outside the list ends every chain of drafts that gets to it, and each 1,000 more cost a draft call ~2 us on two
V100s. SOURCE: a file or folder of text (code, documents), counted with the front end's tokenizer, or a folder of the front
end's captures (capture-*.jsonl[.zst], front/capture.py), whose replies are counted: a list made from captures says what
its clients write about, so keep it where they are. A source counts by its weight (default 1) whatever its size. The
list is LIST.bin's tokens (data/draft_vocab_en.bin: common English), then the most used until there are SIZE. Prints what
share of each source is outside LIST.bin and outside the new list."""
import array
import collections
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "front/vendor")]
TEXT = {".py", ".ts", ".tsx", ".js", ".mjs", ".c", ".h", ".hpp", ".cpp", ".cu", ".rs", ".go", ".java", ".sh", ".sql", ".md", ".rst", ".txt", ".json", ".yml",
        ".yaml", ".toml", ".html", ".css"}
FILE, SOURCE = 200_000, 12_000_000   # characters of a file, and of a source, at most


def captured(folder):
    n = collections.Counter()
    for f in sorted(folder.glob("capture-*.jsonl*")):
        cat = ["zstd", "-dc", "--long=27", str(f)] if f.suffix == ".zst" else ["cat", str(f)]
        with subprocess.Popen(cat, stdout=subprocess.PIPE) as p:
            for line in p.stdout:
                n.update(json.loads(line)["out"])
        if p.returncode:
            raise SystemExit(f"{f}: {cat[0]} gave {p.returncode}")
    return n


def written(path, tok):
    """The files in an order of their own (a hash of the name), so that a cut at SOURCE is a sample of all of them."""
    files = [path] if path.is_file() else [f for f in path.rglob("*") if f.suffix in TEXT and f.is_file() and not {"test", "tests", ".git"} & set(f.parts)]
    n, got = collections.Counter(), 0
    for f in sorted(files, key=lambda f: __import__("zlib").crc32(str(f).encode())):
        try:
            text = f.read_text(encoding="utf-8")[:FILE]
        except (OSError, UnicodeDecodeError):
            continue
        if not text or max(map(len, text.split("\n"))) > 1500:   # minified, data
            continue
        n.update(tok.encode(text))
        got += len(text)
        if got > SOURCE:
            break
    return n


def main(argv):
    keep = []
    if "--keep" in argv:
        i = argv.index("--keep")
        keep = read(argv[i + 1])
        del argv[i:i + 2]
    if len(argv) < 3:
        raise SystemExit(__doc__)
    out, size, tok, counts, use = Path(argv[0]), int(argv[1]), None, {}, collections.Counter()
    for s in argv[2:]:
        name, _, w = s.partition(":")
        path = Path(name)
        if path.is_dir() and any(path.glob("capture-*.jsonl*")):
            n = captured(path)
        else:
            if tok is None:
                from front.server import load_tokenizer
                tok = load_tokenizer(ROOT / "data/tokenizer")
            n = written(path, tok)
        total = sum(n.values())
        if not total:
            raise SystemExit(f"{name}: nothing to count")
        counts[name] = n
        for t, k in n.items():
            use[t] += float(w or 1) * k / total
        print(f"{name}: {total} tokens, {len(n)} kinds", flush=True)
    ids = set(keep)
    for t, _ in sorted(use.items(), key=lambda x: (-x[1], x[0])):
        if len(ids) >= size:
            break
        ids.add(t)
    array.array("i", sorted(ids)).tofile(out.open("wb"))
    for name, n in counts.items():
        def outside(s):
            return 100 * sum(k for t, k in n.items() if t not in s) / sum(n.values())
        print(f"{name}: outside {'the kept list ' + format(outside(set(keep)), '.2f') + '%, ' if keep else ''}this one {outside(ids):.2f}%")
    print(f"{out}: {len(ids)} tokens")


def read(path):
    a = array.array("i")
    a.frombytes(Path(path).read_bytes())
    return a


if __name__ == "__main__":
    main(sys.argv[1:])
