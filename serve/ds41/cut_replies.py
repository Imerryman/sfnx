"""What a server reads again after a reply that was cut short: python3 cut_replies.py [URL]

A conversation of ~3,000 tokens with tools; its reply is cut at N tokens (max_tokens), then the next turn is sent with the piece in the history. Where
the piece ended (in the thinking, in the text, in a tool call) and how it was sent back: as it was, or as clients do it that drop a half-written call
or put a word where there is no text. held: what the engine went on from; all of it is the first prompt and the piece, less one token."""
import http.client, json, sys, urllib.parse

u = urllib.parse.urlparse(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8097")
TOOLS = [dict(type="function", function=dict(name="read_file", description="Read a file.", parameters=dict(type="object", properties=dict(path=dict(type="string"), offset=dict(type="integer"), limit=dict(type="integer")), required=["path"])))]
RULE = "\n".join(f"{i}. Rule {i}: when a file named part_{i * 7 % 97}.py is mentioned, read it before you say anything about it, and quote line {i * 13 % 211} of it." for i in range(1, 75))


def ask(messages, most, think, seed):
    body = dict(model=MODEL, messages=messages, tools=TOOLS, max_tokens=most, temperature=0.6, top_p=0.95, seed=seed, stream=True, stream_options=dict(include_usage=True), reasoning_effort=think)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r, said, thought, calls, use, fin = c.getresponse(), [], [], {}, {}, None
    if r.status != 200: raise SystemExit(f"HTTP {r.status}: {r.read(300)!r}")
    while line := r.readline():
        if not line.startswith(b"data:") or b"[DONE]" in line: continue
        f = json.loads(line[5:])
        if "error" in f: raise SystemExit(str(f["error"])[:300])
        use = f.get("usage") or use
        for ch in f.get("choices") or []:
            d, fin = ch.get("delta") or {}, ch.get("finish_reason") or fin
            thought.append(d.get("reasoning_content") or ""), said.append(d.get("content") or "")
            for x in d.get("tool_calls") or []:
                k = calls.setdefault(x.get("index", 0), dict(id="", type="function", function=dict(name="", arguments="")))
                k["id"] = x.get("id") or k["id"]
                for n in ("name", "arguments"): k["function"][n] += (x.get("function") or {}).get(n) or ""
    c.close()
    return "".join(thought), "".join(said), [calls[i] for i in sorted(calls)], use, fin


c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
c.request("GET", "/v1/models")
MODEL = json.loads(c.getresponse().read())["data"][0]["id"]
c.close()
for think in ("high", "none"):
    for k, most in enumerate((12, 30, 55, 80, 120, 170)):
        for way in ("as it was", "call dropped", "a word for the text"):   # each in a conversation of its own: what the lane holds is this very reply
            base = [dict(role="system", content=f"Conversation {think} {k} {way}. You are a coding agent.\n{RULE}"), dict(role="user", content=f"Explain in two sentences what part_{k + 3}.py is likely to hold, then read it with the tool.")]
            thought, said, calls, use, fin = ask(base, most, think, 5 + k)
            where = "whole" if fin != "length" else "in a call" if calls else "in the text" if said.strip() else "in the thinking"
            if way == "call dropped" and where != "in a call" or way == "a word for the text" and where != "in the thinking": continue
            lane = use["prompt_tokens"] + use["completion_tokens"]
            reply = dict(role="assistant", content=said or None)
            if thought: reply["reasoning_content"] = thought
            if calls and way != "call dropped": reply["tool_calls"] = calls
            if way == "a word for the text": reply["content"] = "(cut off)"
            after = dict(role="tool", tool_call_id=calls[0]["id"], content="x = 1\n" * 20) if "tool_calls" in reply else dict(role="user", content="Go on.")
            try: *_, use2, _ = ask(base + [reply, after], 4, think, 1)
            except SystemExit as e: print(f"thinking {think}, {most:>3} tokens, ended {where}, sent back {way}: {e}", flush=True); continue
            held = use2["prompt_tokens_details"]["cached_tokens"]
            print(f"thinking {think}, {most:>3} tokens, ended {where}, sent back {way}: {held} of {lane} held, {lane - held} short; {use2['prompt_tokens'] - held} read", flush=True)
