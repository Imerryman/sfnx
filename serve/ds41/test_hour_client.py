"""hour_client.py: a conversation begins again before the context's end, and never sends one that is too long."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hour_client as H


class Server:   # says that a prompt has 100,000 tokens, and `read` more for each turn since
    args = type("Args", (), dict(even=False))()

    def __init__(self, read): self.read, self.sent, self.held = read, [], {}

    def ask(self, who, messages, tools, seed, phase, most=None):
        n = 100_000 + self.read * (len(messages) - 5) // 2
        self.sent.append((n, [m["content"] for m in messages[:4]]))
        return dict(prompt=n, n=500, finish="stop"), dict(role="assistant", content="so"), []


def session(server):
    d = dict(messages=[dict(role="system", content="s"), dict(role="user", content="task")] + [m for k in range(6) for m in (dict(role="assistant", content=f"a{k}"), dict(role="tool", content=f"t{k}"))], tools=[], caps=[100])
    return H.Session(server, "a", d, type("Repo", (), dict(files={}))(), 1)


def test_begins_again():
    server = Server(5000)
    s = session(server)
    for _ in range(120):
        s.turn("four")
    sizes = [n for n, _ in server.sent]
    assert max(sizes) < 262_144 - 500 and s.begun >= 3
    begins = [i for i in range(1, len(sizes)) if sizes[i] < sizes[i - 1]]
    assert len(begins) == s.begun - 1
    first, again = server.sent[0][1], server.sent[begins[0]][1]
    assert again[:2] == first[:2] and again[2:] != first[2:]   # the same task, its exchanges in another order


def test_a_short_one_goes_on():
    server = Server(10)
    s = session(server)
    for _ in range(50):
        s.turn("four")
    assert s.begun == 1 and len(server.sent[-1][1]) == 4
