#!/usr/bin/env python3
"""thinking_tokens.py TURNS.jsonl SAID.jsonl: agent_bench.py's turns again on stdout, each with "thinking": how many of its tokens came before and with </think> (its texts in SAID.jsonl, counted
with the model's tokenizer). In the server's image, which has what the tokenizer needs: draft_windows.sh."""
import json, os, sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root / "front/vendor"))
import strata_tokenizer as ST                                 # noqa: E402

d = root / "data" / os.environ.get("TOKENIZER", "tokenizer-ds41")
vocab = json.loads((d / "vocab.json").read_text())
names = [None] * len(vocab)
for k, i in vocab.items(): names[i] = k
tok = ST.Tokenizer(names, (d / "merges.txt").read_text().split("\n"), json.loads((d / "token_type.json").read_text()), pre=json.loads((d / "tokenizer.json").read_text())["pre"])
said = {}
for l in open(sys.argv[2]):
    r = json.loads(l); said.setdefault((r["phase"], r["who"], r["seed"]), []).append(r)
for l in open(sys.argv[1]):
    r = json.loads(l); s = said.get((r["phase"], r["who"], r["seed"]))
    if "error" in r or not s: continue
    t = s.pop(0)["thought"]
    print(json.dumps(dict(r, thinking=min(r["n"], len(tok.encode(t)) + 1) if t else 0)))
