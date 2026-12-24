"""Prompts no policy or setting was chosen on: six coding tasks, six that are not, and two long reads, as token files for the lab
(h_NAME.bin) and as texts for serve_ab.py (texts.json), with a manifest of their hashes.

    .venv/bin/python serve/ds41/held_prompts.py OUT_DIR        (needs the regex package)

The two long ones quote docs/config.md and front/server.py, so their hashes hold for one revision of those files."""
import hashlib, json, struct, sys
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
ref = json.loads((R / "ref/ds41_prompts.json").read_text())["tasks"]
for name in ref:   # the same ids as the prompts already here, or none are written
    if tok.encode(ref[name]["prompt"], parse_special=True) != ref[name]["prompt_ids"]: raise SystemExit(f"the tokenizer differs on {name}")
code = {
 'lru': "Write a Python class LRUCache(capacity) with get(key) and put(key, value), both O(1), built on a dict and a doubly linked list you write yourself. Include a short docstring for each method and raise ValueError for a capacity below one.",
 'csv': "Write a C function `int parse_csv_line(const char *line, char ***fields)` that splits one CSV line into newly allocated fields, handling quoted fields, doubled quotes and empty fields. Return the field count, or -1 on a malformed line. Also write free_fields.",
 'sql': "Given tables orders(id, customer_id, placed_at, total_cents) and customers(id, name, region), write a PostgreSQL query that returns, for each region and month of 2025, the revenue, the number of distinct customers, and the change in revenue against the previous month in percent. Explain the window function you used.",
 'rust': "Implement in Rust a fixed-size ring buffer `RingBuffer<T, const N: usize>` with push (overwriting the oldest), pop, len, is_full and an iterator from oldest to newest. Add unit tests for wrap-around.",
 'js': "Write a dependency-free JavaScript function debounceAsync(fn, ms) that returns a debounced function whose promise resolves with the result of the call that finally ran. Calls superseded by a later one should resolve with the same result. Then describe one edge case.",
 'review': "Find the bugs in this Go function and give a corrected version.\n\nfunc merge(a, b map[string][]int) map[string][]int {\n\tout := a\n\tfor k, v := range b {\n\t\tout[k] = append(out[k], v...)\n\t\tgo func() { sort.Ints(out[k]) }()\n\t}\n\treturn out\n}\n",
}
other = {
 'tides': "Explain to a curious twelve-year-old why there are two high tides a day and not one. Use an everyday comparison and avoid formulas.",
 'letter': "Write a polite but firm letter to a landlord about a heating system that has failed three times this winter. Mention that repairs were promised twice, ask for a permanent fix within ten days, and keep it under 250 words.",
 'story': "Write the opening scene of a short story set in a lighthouse during its last week of operation. Two characters, no names, and the weather must matter to what happens.",
 'german': "Translate into German and then list the three phrases that were hardest to translate, with a reason for each: \"By the time the committee had made up its mind, the opportunity was long gone, and nobody seemed particularly bothered about it.\"",
 'maths': "A tank fills through pipe A in 6 hours and through pipe B in 9 hours, and drains through pipe C in 12 hours. All three are opened on an empty tank, and C is closed after 3 hours. How long does the tank take to fill in total? Show each step and check the answer.",
 'plan': "A small bakery sells 180 loaves a day at 4.50 each, with ingredient costs of 1.20 a loaf and fixed costs of 9,000 a month. The owner is thinking of opening on Sundays. List what to find out before deciding, and work through a break-even estimate with sensible assumptions.",
}
long = {
 'long_doc': "Summarise the following settings reference for an operator who has five minutes. Group the settings by purpose.\n\n" + (R / "docs/config.md").read_text()[:9000],
 'long_py': "Review this Python code. List the three riskiest parts, with the line that worries you and a safer version.\n\n" + (R / "front/server.py").read_text()[60000:69000],
}
thinking = {   # (these begin their answer with a thought)
 'think': "Three friends share a flat. Rent is 1,410 a month and is split by the size of the rooms: 14, 17 and 22 square metres. The one with the smallest room pays the 63 a month for internet alone, and the other two settle their share of it with him every quarter. What does each pay in a quarter, and who owes whom how much? Check your result.",
}
out, man = Path(sys.argv[1]), {}
out.mkdir(parents=True, exist_ok=True)
for group, items in (("code", code), ("other", other), ("long", long), ("thinking", thinking)):
    for name, text in items.items():
        ids = tok.encode("<｜begin▁of▁sentence｜><｜User｜>" + text + ("<｜Assistant｜><think>" if group == "thinking" else "<｜Assistant｜></think>"), parse_special=True)
        b = struct.pack("<I6sIq", 6, b"tokens", 1, len(ids)) + struct.pack(f"<{len(ids)}f", *ids)
        (out / f"h_{name}.bin").write_bytes(b)
        man[name] = {"group": group, "ids": len(ids), "sha256": hashlib.sha256(b).hexdigest()}
(out / "manifest.json").write_text(json.dumps(man, indent=1))
(out / "texts.json").write_text(json.dumps({**code, **other, **long, **thinking}, indent=1))
print({k: v["ids"] for k, v in man.items()})
