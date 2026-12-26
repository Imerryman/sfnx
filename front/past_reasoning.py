"""front/past_reasoning.py - the reasoning that earlier replies come back with, whatever a client calls it.

A model that finds its earlier turns without their reasoning thinks all of it again, at every step of an agent.  This server writes a reply's
reasoning as `reasoning_content` (chat), `thinking` blocks (messages) and reasoning items (responses), and most clients send back what they
got.  Others name the field themselves, or bring a conversation that began at another server: `reasoning` (vLLM, OpenRouter), `reasoning_text`
(Copilot), `thinking` (Ollama), `reasoning_details` (OpenRouter), `thinking_blocks` (LiteLLM), or parts of the content.  All of these are read.
What holds no text to read (encrypted for another server, a summary alone) is counted, so that nothing goes without a word."""
from __future__ import annotations

import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

# An assistant message's fields, the first with more than blanks wins: the others hold the same text again, or nothing beside the real one
TEXT_FIELDS = ("reasoning_content", "reasoning", "reasoning_text", "thinking")
PART_FIELDS = ("reasoning_details", "thinking_blocks")
TEXT_KINDS = ("reasoning.text", "reasoning_text", "reasoning", "thinking", "text", None)   # a part's types whose text is reasoning
CONTENT_KINDS = ("thinking", "reasoning", "reasoning_text", "redacted_thinking")           # ... and those that are reasoning inside a content
# Types that hold no text to read, by the names other servers give them.  Only these are said by name: a type is the client's own text, and
# any other is "other"
UNREAD_KINDS = ("reasoning.encrypted", "reasoning.summary", "encrypted", "summary", "redacted_thinking")

# A thinking block's signature on /v1/messages: a mark with its version, the same for every block, so it tells nothing of the text.  A block
# without one, or with another server's, is read all the same.
SIGNATURE = "sfnx1"


@dataclass
class Past:
    """What the earlier replies of one request came back with: kinds and counts, never text."""
    client: str = ""
    path: str = ""                                     # the API it came by
    unread: Counter = field(default_factory=Counter)   # a form without text to read -> how many replies had nothing else
    replies: list = field(default_factory=list)        # of each reply: whether it came with reasoning, and its calls' ids

    def saw(self, messages: list[dict], call_id: str = "id") -> None:
        self.replies = [(has_reasoning(m), [c[call_id] for c in m.get("tool_calls") or [] if isinstance(c.get(call_id), str)])
                        for m in messages if m.get("role") == "assistant"]


def more_than_blanks(text) -> bool:
    """What counts as reasoning, in a reply that goes out and in one that comes back: blanks alone are none, most templates trim them away."""
    return bool(str(text or "").strip())


def has_reasoning(m: dict) -> bool:
    """Whether a message, as a converter makes it, has any."""
    return more_than_blanks(m.get("reasoning_content"))


class Recent:
    """The last `most` things added: a memory with an end, however long the server runs."""

    def __init__(self, most: int):
        self.most, self.kept, self.lock = most, OrderedDict(), threading.Lock()

    def add(self, x, value=None) -> bool:
        """Whether it was not there."""
        with self.lock:
            new = x not in self.kept
            self.kept[x] = value
            while len(self.kept) > self.most:
                self.kept.popitem(last=False)
            return new

    def __contains__(self, x) -> bool:
        with self.lock:
            return x in self.kept

    def get(self, x):
        with self.lock:
            return self.kept.get(x)


def client_name(address: str, agent: str | None) -> str:
    """Who sent it, for the log: the address and the program's own name and version."""
    m = re.match(r"[\w.+-]{1,40}(?:/[\w.+-]{1,20})?", agent or "")
    return f"{address} {m.group(0)}" if m else address


def takes_signature(agent: str | None) -> bool:
    """Whether the client of this User-Agent gets one.  Pi (1.4.0) sends a thinking block with an empty signature back as text of the
    reply.  Claude Code (2.1.354) sends it back as it is, but leaves every signed one, whatever the signature, out of the first request
    of a session taken up again."""
    return not (agent or "").startswith("claude-cli/")


def _pieces(where: str, value, kinds=TEXT_KINDS) -> tuple[str, list[str]]:
    """A string, or a list of parts -> (its text, the forms in it that hold none)."""
    if value is None or isinstance(value, str):
        return value or "", []
    if not isinstance(value, list):
        return "", [f"{where} other"]
    text, unread = [], []
    for part in value:
        if isinstance(part, str):
            text.append(part)
        elif isinstance(part, dict) and part.get("type") in kinds:
            more, forms = _pieces(where, part.get("text") if part.get("text") is not None else part.get("thinking"))
            text.append(more)                          # (Mistral's `thinking` is a list of text parts again)
            unread += forms
        else:
            kind = part.get("type") if isinstance(part, dict) else None
            unread.append(f"{where} {kind if kind in UNREAD_KINDS else 'other'}")
    return "".join(text), unread


def of_message(m: dict, past: Past | None = None) -> str:
    """The reasoning of a chat message with the role assistant.  Where all there is are blanks they stay as sent: the model wrote them, and the
    prompt goes on matching what the engine holds."""
    unread, blanks = [], ""
    content = m.get("content")
    inside = [p for p in content if isinstance(p, dict) and p.get("type") in CONTENT_KINDS] if isinstance(content, list) else None
    for where, value in (*((k, m.get(k)) for k in TEXT_FIELDS + PART_FIELDS), ("content", inside)):
        text, forms = _pieces(where, value)
        if more_than_blanks(text):
            return text
        blanks = blanks or text
        unread += forms
    return nothing_in(unread, past) or blanks


def nothing_in(forms: list[str], past: Past | None) -> str:
    """A reply with no reasoning to read: the forms it came in instead are counted."""
    if past is not None:
        past.unread.update(set(forms))
    return ""
