"""Two questions to a server that has just loaded: a small one, and one behind 64,000 tokens whose seven codes it has to name (long_prompts.py)."""
import json, os, sys, time, urllib.request

URL, bad = os.environ.get("SERVER_URL", "http://127.0.0.1:8097"), 0
d = json.load(open("/bench/long/l_64k.json"))
for name, text, most, want in (("small", "Which is larger, 9.11 or 9.9? Answer with the number alone.", 20, ["9.9"]), ("long", d["text"], 200, [c for c, _ in d["codes"].values()])):
    body = dict(model="deepseek-v4.1-flash-1214-ud-q4_k_xl", messages=[dict(role="user", content=text)], max_tokens=most, temperature=0, reasoning_effort="none", chat_template_kwargs=dict(enable_thinking=False))
    t0 = time.monotonic()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=500))
    said, t = r["choices"][0]["message"]["content"] or "", r.get("timings") or {}
    found = sum(w in said for w in want)
    bad += found < len(want) and not os.environ.get("REHEARSAL")
    print(f"{name}: {found} of {len(want)} right; {r['usage']['prompt_tokens']} tokens read at {t.get('prompt_per_second')} a second, {r['usage']['completion_tokens']} written at {t.get('predicted_per_second')}; {time.monotonic() - t0:.1f} s", flush=True)
sys.exit(3 if bad else 0)
