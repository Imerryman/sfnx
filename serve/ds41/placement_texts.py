"""Turn an operator's held-out placement prompts into token files.

Usage: python3 serve/ds41/placement_texts.py PROMPTS.json OUT_DIR
PROMPTS maps each of code, prose, think and call to a list of strings. Use
four strings each for code, prose and think, and two for call. The call group
also needs a system string. The inputs stay with the benchmark operator.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from ids_prompt import ds41_ids, write_prompt


def fn(name, text, **props):
    return {"type": "function", "function": {"name": name, "description": text, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": list(props)}}}


TOOLS = [fn("write_file", "Write a text file, replacing it if it is there.", path="Where to", content="All of the file"),
         fn("shell", "Run a command and return its output.", command="The command line")]

def main(prompt_file, output_dir):
    prompts = json.loads(prompt_file.read_text())
    system = prompts.get("system")
    required = {"code": 4, "prose": 4, "think": 4, "call": 2}
    if not isinstance(system, str) or not system.strip():
        raise SystemExit("PROMPTS.json needs a nonempty system string for call prompts")
    for group, count in required.items():
        texts = prompts.get(group)
        if not isinstance(texts, list) or len(texts) != count or not all(isinstance(t, str) and t.strip() for t in texts):
            raise SystemExit(f"PROMPTS.json needs {count} nonempty {group} prompts")
    output_dir.mkdir(parents=True, exist_ok=True)
    for group in required:
        for i, prompt in enumerate(prompts[group], 1):
            messages = [{"role": "user", "content": prompt}]
            request = {"messages": messages, "reasoning_effort": "high" if group == "think" else "none"}
            if group != "think":
                request["chat_template_kwargs"] = {"enable_thinking": False}
            if group == "call":
                messages.insert(0, {"role": "system", "content": system})
                request["tools"] = TOOLS
            write_prompt(output_dir / f"n_{group}{i}.bin", ds41_ids(request))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
