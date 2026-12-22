"""Captured agent sessions played again through the front end, alone and side by side: every turn's request as the client
sent it, but with the engine's own replies in the history, so that a turn goes on from what the engine holds, as it did
then. bench.py runs it for a layout with "replay": a list of phases, {session: turns} each, played one after another, the
sessions of a phase at once. SIX_REPLAY holds a NAME.json a session: {"body": the chat request that opens it, "first":
{"out"}, "turns": [{"after": the messages behind a reply, "gap_s": the pause before the next request, "out": the
recorded reply's tokens, ours at most}]}, cut on the box from its own capture (front/capture.py). They are what clients
sent: only figures leave this file, never text."""
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import service


class Session:
    def __init__(self, name, folder):
        # NAME#k: the session once more from its opening, other seeds
        file, _, again = name.partition("#")
        d = json.loads((Path(folder) / f"{file}.json").read_text())
        self.seed = 1000 * (1 + int(again or 0))
        self.name, self.body, self.turns = name, d["body"], [dict(after=[], gap_s=0.0, out=d["first"]["out"])] + d["turns"]
        self.body.update(model="qfn", stream=True, stream_options=dict(include_usage=True))
        self.at = 0        # the next turn; 0 opens the session with its whole history to read

    def turn(self):
        """One request to its end: the figures. The reply joins the history."""
        t, k = self.turns[self.at], self.at
        time.sleep(t["gap_s"])
        self.body["messages"] += t["after"]
        self.body.update(max_completion_tokens=max(16, t["out"]), seed=self.seed + k)
        sent, first, last, longest, finish, usage = time.monotonic(), None, None, 0.0, None, {}
        said, thought, calls = [], [], {}
        req = Request(service.URL + "/v1/chat/completions", data=json.dumps(self.body).encode(), headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=300) as r:
            for line in r:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                c = json.loads(line[6:])
                if "error" in c:
                    raise RuntimeError(f"replay: {self.name}, turn {k}: {str(c['error'])[:200]}")
                usage = c.get("usage") or usage
                for ch in c.get("choices", []):
                    d, finish = ch.get("delta", {}), ch.get("finish_reason") or finish
                    said.append(d.get("content") or "")
                    thought.append(d.get("reasoning_content") or "")
                    for x in d.get("tool_calls") or []:
                        call = calls.setdefault(x.get("index", 0), dict(id="", type="function", function=dict(name="", arguments="")))
                        call["id"] = x.get("id") or call["id"]
                        for f in ("name", "arguments"):
                            call["function"][f] += (x.get("function") or {}).get(f) or ""
                    if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                        now = time.monotonic()
                        longest = max(longest, now - last) if last else 0.0
                        first, last = first or now, now
        end = time.monotonic()
        reply = dict(role="assistant", content="".join(said) or None)
        if "".join(thought):
            reply["reasoning_content"] = "".join(thought)
        if calls:
            reply["tool_calls"] = [calls[i] for i in sorted(calls)]
        elif not reply["content"]:   # cut while it thought: the template would leave the turn out of the history, its place in the prompt with it
            reply["content"] = "(cut short)"
        self.body["messages"].append(reply)
        self.at += 1
        n, held = usage.get("completion_tokens", 0), (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        first, last = first or end, last or end
        return dict(session=self.name, turn=k, prompt=usage.get("prompt_tokens"), new=usage.get("prompt_tokens", 0) - held, tokens=n, finish=finish,
                    ttft_ms=1e3 * (first - sent), tps=(n - 1) / (last - first) if n > 16 and last > first else None, gap_max_ms=1e3 * longest,
                    began=sent, ended=end)


def phase(plan, sessions):
    """The phase's sessions at once, each its turns; the turns' figures in the order they ended."""
    rows, errors, lock = [], [], threading.Lock()

    def play(s, n):
        try:
            for _ in range(n):
                if s.at == len(s.turns) or errors:
                    return
                row = s.turn()
                with lock:
                    rows.append(row)
        except Exception as x:   # said by the caller's thread
            errors.append(x)

    threads = [threading.Thread(target=play, args=(sessions[name], n)) for name, n in plan.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return sorted(rows, key=lambda r: r["ended"])


def summary(rows):
    """Of a phase: the openings apart, then its other turns."""
    late, opened = [r for r in rows if r["turn"]], [r for r in rows if not r["turn"]]
    q = lambda v, p: sorted(v)[round(p * (len(v) - 1))]
    out = dict(turns=len(late), wall_s=rows[-1]["ended"] - min(r["began"] for r in rows), tokens=sum(r["tokens"] for r in rows))
    if opened:
        out["opened_ms"] = [round(r["ttft_ms"]) for r in opened]
        out["opened_prompt"] = [r["prompt"] for r in opened]
    if late:
        ttft, gaps = [r["ttft_ms"] for r in late], [r["gap_max_ms"] for r in late]
        speeds = [r for r in late if r["tps"]]
        out.update(new_p50=q([r["new"] for r in late], .5), out_p50=q([r["tokens"] for r in late], .5), ttft_ms=q(ttft, .5), ttft_p90_ms=q(ttft, .9),
                   tps=statistics.median(r["tps"] for r in speeds), tps_all=sum(r["tokens"] - 1 for r in speeds) / sum((r["tokens"] - 1) / r["tps"] for r in speeds),
                   gap_max_ms=max(gaps), gaps_over_500=sum(g > 500 for g in gaps), turn_s=statistics.mean((r["ended"] - r["began"]) for r in late))
    return out


def run(label, config, tree, out, watched, plans, front):
    """The front end (the package under `front`) over the layout, the phases, a clean stop. Yields (phase's name, its summary,
    its turns)."""
    path, log = out / f"{label}.config.json", out / f"{label}.front.log"
    path.write_text(json.dumps(config, indent=1))
    env = dict(HOME="/tmp", PATH="/usr/local/cuda/bin:/usr/bin:/bin", LANG="C.UTF-8", PYTHONPATH=str(front), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               PYTHONDONTWRITEBYTECODE="1")
    sessions = {name: Session(name, os.environ["SIX_REPLAY"]) for plan in plans for name in plan}
    with log.open("a") as f:
        p = subprocess.Popen([sys.executable, "-P", "-m", "front.server", "--engine", "sfnx", "--config", str(path)], cwd=tree, env=env, stdout=f, stderr=subprocess.STDOUT)
    watched.append(p)

    def loaded():
        if p.poll() is not None:
            raise RuntimeError(f"replay: the front end ended ({p.returncode}) while starting: {log.read_text()[-600:]}")
        try:
            return service.get("/health")["loaded"]
        except (URLError, OSError, ValueError):
            return False

    try:
        yield "load", dict(load_s=service.until("the engine loaded", loaded, 240)), []
        for i, plan in enumerate(plans):
            rows = phase(plan, sessions)
            yield f"{i + 1}-{'+'.join(plan)}", summary(rows), rows
        p.send_signal(signal.SIGINT)
        if p.wait(60) or service.engines():
            raise RuntimeError(f"replay: a clean stop gave exit {p.returncode}, left {list(service.engines())}")
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        for pid in service.engines().values():
            os.kill(pid, signal.SIGKILL)
        service.until("every engine gone", lambda: not service.engines(), 60)
