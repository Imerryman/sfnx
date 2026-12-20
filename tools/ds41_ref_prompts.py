"""Generate DeepSeek reference prompts and re-tokenized Maya completions (data preparation only).

Run on the dev VM with tokenizers==0.22.2 and jinja2==3.1.6 in a throwaway venv:
  ds41_ref_prompts.py --hf PATH --tasks code-quality.py --smoke quickcode.jsonl
The smoke log omits random nonces. --nonce is a reproducible replacement, not recovery
of the exact original request. The manifest records this difference explicitly.
"""
import argparse
import ast
import json
import struct
from pathlib import Path
from jinja2 import Environment, StrictUndefined
from tokenizers import Tokenizer


def write_prompt(path, ids):
    if not ids or any(not 0 <= i < 129280 for i in ids):
        raise ValueError("invalid prompt ids")
    path.write_bytes(struct.pack("<I6sIq", 6, b"tokens", 1, len(ids)) + struct.pack(f"<{len(ids)}f", *ids))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--smoke", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("ref"))
    ap.add_argument("--long-source", type=Path, help="also save 2048 plain-code tokens for CPU throughput validation")
    ap.add_argument("--nonce", default="3d6b7a9c12e84f50a1b2c3d4e5f67890")
    ap.add_argument("--names", default="intervals,ttl-cache",
                    help="tasks to write (ds41 WP11: all five smoke tasks); an existing manifest's other entries are kept")
    a = ap.parse_args()
    # Read the literal task data without importing or executing the benchmark harness.
    module = ast.parse(a.tasks.read_text())
    tasks = next(ast.literal_eval(node.value) for node in module.body
                 if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TASKS" for t in node.targets))
    tokenizer = Tokenizer.from_file(str(a.hf / "tokenizer.json"))
    env = Environment(undefined=StrictUndefined)
    env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(ValueError(message))
    template = env.from_string((a.hf / "chat_template.jinja").read_text())
    rows = [json.loads(line) for line in a.smoke.read_text().splitlines()]
    manifest = {"original_nonce_recovered": False, "replacement_nonce": a.nonce, "tasks_source": str(a.tasks), "tasks": {}}
    a.out.mkdir(parents=True, exist_ok=True)
    old = a.out / "ds41_prompts.json"
    if old.exists():
        kept = json.loads(old.read_text())
        if kept.get("replacement_nonce") != a.nonce:
            raise ValueError("the existing manifest used another nonce")
        manifest = kept
    names = a.names.split(",")
    for name, task, _ in tasks:
        if name not in names:
            continue
        matches = [r for r in rows if r.get("task") == name]
        if len(matches) != 3:
            raise ValueError(f"{name}: expected three Maya repetitions")
        content = f"[request {a.nonce}]\nReturn only complete Python code with the requested public names. No Markdown, no explanations. " + task
        rendered = template.render(messages=[{"role": "user", "content": content}], enable_thinking=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        expected = tokenizer.encode(matches[0]["text"], add_special_tokens=False).ids + [1]
        write_prompt(a.out / f"ds41_{name}.bin", ids)
        write_prompt(a.out / f"ds41_{name}_maya.bin", expected)
        manifest["tasks"][name] = {"prompt": rendered, "prompt_ids": ids, "expected_ids": expected,
                                    "all_repetitions_identical": len({r["text"] for r in matches}) == 1,
                                    "expected_rep": matches[0]["rep"],
                                    "smoke_prompt_tokens": [r["prompt_tokens"] for r in matches],
                                    "smoke_completion_tokens": [r["completion_tokens"] for r in matches]}
        print(f"{name}: {len(ids)} prompt ids, {len(expected)} completion ids (including EOS)")
    if a.long_source is not None:
        long_ids = [0] + tokenizer.encode(a.long_source.read_text(), add_special_tokens=False).ids[:2047]
        if len(long_ids) != 2048:
            raise ValueError("long-source needs at least 2047 encoded tokens")
        write_prompt(a.out / "ds41_long2k.bin", long_ids)
        manifest["long2k"] = {"source": str(a.long_source), "tokens": 2048, "chat_template": False}
        print("long2k: 2048 plain-code tokens including BOS")
    (a.out / "ds41_prompts.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
