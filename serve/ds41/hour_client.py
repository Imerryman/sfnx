"""agent_bench.py for a long run: a conversation that comes near the end of the context begins again, as somebody at work opens a new one. python3 hour_client.py, arguments as for agent_bench.py; CONTEXT=262144.

It begins with the same exchanges in another order (moved_on), so the server knows its first messages and has the rest to read. The bench's own client stays as it is: the runs with fixed replies are sealed with its checksum."""
import os

import agent_bench as B

ROOM = 12_000   # tokens that have to be left for a turn: the longest read of a set (some 5,000), a reply, and what the count before it did not know


class Session(B.Session):
    def __init__(self, client, name, d, repo, seed):
        super().__init__(client, name, d, repo, seed)
        self.fresh, self.size, self.begun = d, 0, 1

    def turn(self, phase, most=None):
        if self.size > int(os.environ.get("CONTEXT", "262144")) - ROOM:
            self.fresh = B.moved_on(self.fresh)
            self.messages, self.size, self.begun = list(self.fresh["messages"]), 0, self.begun + 1
        row = super().turn(phase, most)
        self.size = row.get("prompt", 0) + row.get("n", 0)
        return row


if __name__ == "__main__":
    B.Session = Session
    B.main()
