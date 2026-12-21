# SPDX-License-Identifier: MIT
"""Derive expected input IDs offline using the pinned frontend and tokenizer pack."""

import argparse
import os
from pathlib import Path
import sys

from cases import BASE, PLANS, PROMPT_SUFFIX, USER, encode, sha


def build(source):
    sys.path.insert(0, str(source))
    from front.frontend import DS41, ChatTemplate, openai_to_messages
    from front.server import load_tokenizer

    pack = source / "data/tokenizer-ds41"
    tok = load_tokenizer(pack)
    template = ChatTemplate(pack / "chat_template.jinja")
    prompts = {}
    for groups in PLANS.values():
        for group in groups:
            for call in group:
                key = sha(encode(call.messages))
                if key not in prompts:
                    messages, tools, kw = openai_to_messages(call.body("offline"))
                    text = template.render(messages, tools=DS41.tools(tools), **DS41.kwargs(kw))
                    ids = tok.encode(text, parse_special=True)
                    if ids[-2:] != PROMPT_SUFFIX:
                        raise ValueError(f"no-thinking template suffix changed for {call.name}")
                    prompts[key] = ids

    seed = PLANS["cache-seed"][0][0]
    seed_ids = prompts[sha(encode(seed.messages))]
    boundaries = [i for i, token in enumerate(seed_ids) if token == USER]
    if len(boundaries) != 2 or boundaries[-1] <= 1024:
        raise ValueError("cache seed has no substantial second-user checkpoint")
    return {
        "base": BASE,
        "files": {p.name: sha(p.read_bytes()) for p in sorted(pack.iterdir()) if p.is_file()},
        "cache_checkpoint_position": boundaries[-1],
        "input_ids": prompts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="read-only checkout at the documented source pin",
    )
    args = parser.parse_args()
    # These frozen prompts contain no literal template control strings and hence need no literal masking.
    os.environ.pop("STRATA_KEEP_EMPTY_TURNS", None)
    sys.stdout.buffer.write(encode(build(args.source.resolve())) + b"\n")


if __name__ == "__main__":
    main()
