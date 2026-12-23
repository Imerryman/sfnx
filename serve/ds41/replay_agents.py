"""Two captured agent sessions played again at a running server, alone and side by side, as the Qwen engine's bench played them (sfnx fork 03426f2,
bench/six/replay.py), so that the figures stand beside each other: ten turns of a alone, then twenty more of it beside thirty of b, whose opening of
120,000 tokens is read meanwhile. Every request as the client sent it, with this model's own replies in the history and the client's pauses.

    replay_agents.py --url http://127.0.0.1:8097 [--set /bench/replay] [--label replay] [PHASE...]        PHASE: a:10  a:20,b:30  b:10 (the default: the first two)

--free N: replies end where the model ends them, N tokens at most, instead of at the recorded length. A reply that was cut is no whole turn: the engine
goes on from its last checkpoint and reads up to 2,300 tokens again, which a client that lets it finish never sees (run 1222-235320-replay: DeepSeek's
turns read 2,297 new tokens at the median, recorded were 1,185). A user who stops a reply does see it: both ways are worth a run. again: what a turn
read once more, of the tokens this session's last request left in the engine; the Qwen run of 2026-12-22 cut its replies too (at most 531 again).

SET/NAME.json: {"body": the opening request, "first": {"out"}, "turns": [{"after": messages, "gap_s", "out": the recorded reply's tokens, ours at
most}]}. They are what somebody's client sent: only figures leave this program, never text, and the files stay on the box."""
import argparse, http.client, json, os, statistics as st, sys, threading, time, urllib.parse
from pathlib import Path


class Session:
    def __init__(self, name, folder, model):
        d = json.loads((Path(folder) / f"{name}.json").read_text())
        self.name, self.body, self.turns, self.at = name, d["body"], [dict(after=[], gap_s=0.0, out=d["first"]["out"])] + d["turns"], 0
        self.lane, self.cut = 0, False   # what the last request left in the engine (its last token is never fed), and whether its reply was cut
        self.body.update(model=model, stream=True, stream_options=dict(include_usage=True))

    def turn(self, host, port, label, phase, free=0):
        t, k = self.turns[self.at], self.at
        time.sleep(t["gap_s"])
        self.body["messages"] += t["after"]
        self.body.update(max_completion_tokens=free or max(16, t["out"]), seed=1000 + k)
        at, fin, usage, timings, said, thought, calls = [], None, {}, {}, [], [], {}
        conn, sent = http.client.HTTPConnection(host, port, timeout=900), time.monotonic()
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(self.body), {"Content-Type": "application/json"})
            r = conn.getresponse()
            if r.status != 200: raise RuntimeError(f"HTTP {r.status}: {r.read(200)!r}")
            while line := r.readline():
                now = time.monotonic()
                if not line.startswith(b"data:") or b"[DONE]" in line: continue
                c = json.loads(line[5:])
                if "error" in c: raise RuntimeError(str(c["error"])[:200])
                usage, timings = c.get("usage") or usage, c.get("timings") or timings
                for ch in c.get("choices") or []:
                    d, fin = ch.get("delta") or {}, ch.get("finish_reason") or fin
                    said.append(d.get("content") or "")
                    thought.append(d.get("reasoning_content") or "")
                    for x in d.get("tool_calls") or []:
                        call = calls.setdefault(x.get("index", 0), dict(id="", type="function", function=dict(name="", arguments="")))
                        call["id"] = x.get("id") or call["id"]
                        for f in ("name", "arguments"): call["function"][f] += (x.get("function") or {}).get(f) or ""
                    if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"): at.append(now)
        finally:
            conn.close()
        reply = dict(role="assistant", content="".join(said) or None)
        if "".join(thought): reply["reasoning_content"] = "".join(thought)
        if calls and fin == "tool_calls": reply["tool_calls"] = [calls[i] for i in sorted(calls)]
        elif not reply["content"]: reply["content"] = "(cut off)"
        self.body["messages"].append(reply)
        self.at += 1
        n, held, end = usage.get("completion_tokens", 0), (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0), time.monotonic()
        first, last, gaps = at[0] if at else end, at[-1] if at else end, [y - x for x, y in zip(at, at[1:])]
        again, after_cut, self.lane, self.cut = max(0, self.lane - held), self.cut, usage.get("prompt_tokens", 0) + n - 1, fin == "length"
        return dict(held=held, again=again, after_cut=after_cut, label=label, phase=phase, who=self.name, turn=k, prompt=usage.get("prompt_tokens", 0), new=usage.get("prompt_tokens", 0) - held, n=n, wanted=t["out"], finish=fin,
                    first=first - sent, speed=(n - 1) / (last - first) if n > 16 and last > first else None, pause=max(gaps, default=0.0), read_ms=timings.get("prompt_ms"),
                    draft_n=timings.get("draft_n"), draft_n_accepted=timings.get("draft_n_accepted"), sent=sent, last=last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phases", nargs="*")
    ap.add_argument("--url", default=os.environ.get("SERVER_URL", "http://127.0.0.1:8097"))
    ap.add_argument("--set", default="/bench/replay")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--label", default="replay")
    ap.add_argument("--free", type=int, default=0)
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214-ud-q4_k_xl")
    a = ap.parse_args()
    u, out, sessions, failed = urllib.parse.urlparse(a.url), Path(a.out), {}, 0
    q = lambda v, p: sorted(v)[round(p * (len(v) - 1))]
    for i, phase in enumerate(a.phases or ["a:10", "a:20,b:30"]):
        if (out / "yield").exists():
            print(f"{a.label}: gave the cards up before {phase}", flush=True)
            break
        plan = {x.split(":")[0]: int(x.split(":")[1]) for x in phase.split(",")}
        for n in plan: sessions.setdefault(n, Session(n, a.set, a.model))
        rows, errors, lock = [], [], threading.Lock()

        def play(s, n, phase=phase, rows=rows, errors=errors, lock=lock):
            try:
                for _ in range(n):
                    if s.at == len(s.turns) or errors: return
                    r = s.turn(u.hostname, u.port, a.label, phase, a.free)
                    with lock: rows.append(r)
            except Exception as x:
                errors.append(f"{s.name}, turn {s.at}: {x!r}"[:300])
        ts = [threading.Thread(target=play, args=(sessions[n], k)) for n, k in plan.items()]
        for t in ts: t.start()
        for t in ts: t.join()
        with open(out / f"{a.label}.replay.jsonl", "a") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        late, opened, fast = [r for r in rows if r["turn"]], [r for r in rows if not r["turn"]], [r for r in rows if r["turn"] and r["speed"]]
        line = f"{a.label} {i + 1} {phase}: {len(rows)} turns, {sum(r['n'] for r in rows)} tokens" + (f" in {max(r['last'] for r in rows) - min(r['sent'] for r in rows):.0f} s" if rows else "")
        if opened: line += "; opened " + ", ".join(f"{r['who']} {r['prompt']} in {r['first']:.1f} s" for r in opened)
        if late and fast:
            whole = [r for r in late if r["finish"] == "tool_calls"]
            again = "; ".join(f"after a {w} reply {sum(r['again'] > 0 for r in x)} of {len(x)} turns read tokens again (p50 {q([r['again'] for r in x], .5)}, most {max(r['again'] for r in x)}), first word p50 {q([r['first'] for r in x], .5):.2f} s"
                              for w, x in (("cut", [r for r in late if r["after_cut"]]), ("whole", [r for r in late if not r["after_cut"]])) if x)
            line += (f"; {len(late)} short turns ({len(whole)} ended in a call): new p50 {q([r['new'] for r in late], .5)}, out p50 {q([r['n'] for r in late], .5)}, first word p50 {q([r['first'] for r in late], .5):.2f} s, "
                     f"p90 {q([r['first'] for r in late], .9):.2f}, not the read {st.median(r['first'] - (r['read_ms'] or 0) / 1e3 for r in late):.2f}; tok/s median {st.median(r['speed'] for r in fast):.1f}, over all {sum(r['n'] - 1 for r in fast) / sum((r['n'] - 1) / r['speed'] for r in fast):.1f}; "
                     f"a turn {st.mean(r['last'] - r['sent'] for r in late):.2f} s on average; longest pause {max(r['pause'] for r in late):.2f} s, {sum(r['pause'] > 0.5 for r in late)} over half a second; {again}")
        if errors: line, failed = line + f"; ERROR {errors[0]}", failed + 1
        print(line, flush=True)
        with open(out / "summary.txt", "a") as f: f.write(line + "\n")
        if errors: break
    sys.exit(3 if failed else 0)


if __name__ == "__main__":
    main()
