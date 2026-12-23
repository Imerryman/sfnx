"""Texts for placement8.sh that no starting placement was made from: pairs for two streams, as token files for the lab (n_NAME.bin).

    .venv/bin/python serve/ds41/placement_texts.py OUT_DIR        (needs the regex and jinja2 packages)

Code and prose are asked for with the thinking off, `think` with it on, `call` is an agent that is to write a file through its tool."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from ids_prompt import ds41_ids, write_prompt

CODE = [
    "Write a C++20 class ThreadPool with a bounded queue: submit() takes any callable and returns a std::future, the destructor runs what "
    "is queued and joins. No busy waiting. Then a small main() that shows it with twenty jobs.",
    "Write a Python function diff_lines(a, b) that returns the shortest edit script between two lists of lines (Myers' algorithm, linear "
    "space is not needed), as a list of (op, line) pairs, and a function that prints it like diff -u with three lines of context.",
    "Write a small JSON parser in Kotlin with sealed classes for the values. Report the line and column of the first error. Handle escapes "
    "and surrogate pairs in strings, and numbers with exponents.",
    "Write a bash script that keeps the last N compressed copies of a log file, never loses a line while the program goes on writing, works "
    "with spaces in the path and says what it did. Explain each safety measure in a comment.",
]
PROSE = [
    "Write a farewell speech for a harbour ferry that is taken out of service after forty-one years, to be read by its last captain. Plain "
    "words, one funny moment, no poem.",
    "Explain to somebody with their first garden how compost works, what usually goes wrong in the first year and how one notices early.",
    "Write a letter from a grandmother to her grandson, who starts his first job in a city she has never seen.",
    "Describe a covered market at six in the morning, before the customers come, through the eyes of the woman who unlocks the gates.",
]
THINK = [
    "Six people sit in a row at the cinema. Ana is not at an end. Ben sits two seats left of Cleo. Dora and Emil are neighbours, but Emil "
    "does not sit next to Ana. Felix sits further right than Dora. In how many ways can they sit?",
    "A job that runs every night fails about one night in ten, always after midnight, never on the same step, and never when it is started by "
    "hand. The machine has two time zones configured in different places. What would you check, in which order, and why?",
    "A bakery can lease an oven for 420 a month over five years, or buy it for 19,500 and sell it for a quarter of that afterwards. It pays "
    "7% interest on its loan and saves 60 a month in power with the bought one. Which is cheaper, and what would turn the answer around?",
    "Three workshops share one truck. Each needs it twice a week for half a day, two of them never on a Monday, one only in the morning, and "
    "the truck is in service on Wednesday afternoon. Find a weekly plan, or show that there is none.",
]


def fn(name, text, **props):
    return {"type": "function", "function": {"name": name, "description": text, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": list(props)}}}


TOOLS = [fn("write_file", "Write a text file, replacing it if it is there.", path="Where to", content="All of the file"),
         fn("shell", "Run a command and return its output.", command="The command line")]
SYSTEM = "You keep a small company's servers running. Do one thing at a time, through the tools. Say in one sentence what you do next, then do it."
CALL = [
    "Write /srv/backup/nightly.sh: dump the PostgreSQL databases one by one, compress them, keep fourteen days, stop with a clear message if "
    "less than 20 GB are free, and log to syslog.",
    "Write /etc/nginx/conf.d/shop.conf for shop.example.com: HTTPS only, HTTP/2, a cache for the pictures, two upstream servers of which one "
    "is a spare, and a page for when both are down.",
]
off = dict(reasoning_effort="none", chat_template_kwargs={"enable_thinking": False})

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, texts in (("code", CODE), ("prose", PROSE), ("think", THINK), ("call", CALL)):
        for i, text in enumerate(texts, 1):
            messages = [{"role": "user", "content": text}]
            if name == "call":
                request = dict(messages=[{"role": "system", "content": SYSTEM}, *messages], tools=TOOLS, **off)
            else:
                request = dict(messages=messages, reasoning_effort="high") if name == "think" else dict(messages=messages, **off)
            write_prompt(out / f"n_{name}{i}.bin", ds41_ids(request))
