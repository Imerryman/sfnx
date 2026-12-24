"""Prepare fixed-length code prompts offline with the official HF tokenizer.

Data preparation only; permitted on the dev VM with the implementers' caps.
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--site", type=Path, help="existing tokenizers site-packages")
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("ref"))
    a = ap.parse_args()
    if a.site:
        sys.path.insert(0, str(a.site))
    from tokenizers import Tokenizer

    source = a.source.read_bytes()
    if len(source) > 2 * 1024 * 1024:
        raise ValueError("code source exceeds 2 MiB")
    tokenizer_file = a.hf / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_file))
    ids = [0] + tok.encode(source.decode("utf-8"), add_special_tokens=False).ids
    if len(ids) < 13728 or any(not 0 <= i < 129280 for i in ids):
        raise ValueError("source needs at least 13727 valid code tokens")
    a.out.mkdir(parents=True, exist_ok=True)
    for count in (2048, 13600):
        path = a.out / f"ds41_code{count}.bin"
        path.write_bytes(struct.pack("<I6sIq", 6, b"tokens", 1, count)
                         + struct.pack(f"<{count}f", *ids[:count]))
        print(f"{path}: {count} tokens including BOS, public code without repetition")
        continuation = a.out / f"ds41_code{count}-cont.lgr"
        continuation.write_bytes(struct.pack("<4sIi", b"LGR1", 0, count)
                                 + struct.pack(f"<{count}i", *ids[:count])
                                 + struct.pack("<i", 128)
                                 + b"".join(struct.pack("<if", token, 0.) for token in ids[count:count + 128]))
        print(f"{continuation}: 128 following code tokens, teacher forcing (K=0)")
    manifest = {"source": str(a.source), "source_sha256": hashlib.sha256(source).hexdigest(),
                "tokenizer_sha256": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(),
                "source_tokens_including_bos": len(ids), "lengths": [2048, 13600],
                "continuation_tokens": 128,
                "chat_template": False, "bos": 0, "add_special_tokens": False}
    (a.out / "ds41_code_prompt.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
