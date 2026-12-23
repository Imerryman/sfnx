"""The trial's stop rule and its time estimate (quality_side.sh holds the rule in words).

    quality_gate.py watch POLYGLOT_DIR             writes POLYGLOT_DIR/stop when the rule says so, and again if it is taken away; ends with the run
    quality_gate.py estimate URL LANES IDS.json    how long 60, 120 and 225 exercises take at the speed LANES streams have now"""
import json, sys, threading, time, urllib.request
from pathlib import Path

LOOKS = {60: 42, 120: 88}                        # exercises: stop when at most so many are right within two tries
TOKENS, SHARE, TESTS_S = 10300, 0.85, 20         # Nano's mean an exercise on the first 60; how full the lanes stay; edits and tests an exercise


def look(order, right):
    """the first look the results so far fail, or None"""
    for n, most in LOOKS.items():
        first = order[:n]
        if all(e in right for e in first) and sum(right[e] for e in first) <= most: return n, sum(right[e] for e in first)
    return None


def watch(folder):
    P = Path(folder)
    order, said = [l.strip() for l in (P / "order.txt").read_text().splitlines() if l.strip()], False
    while True:
        right = {}
        f = P / "flash.done.jsonl"
        for l in f.read_text().splitlines() if f.exists() else []:
            r = json.loads(l)
            if r.get("outcomes"): right[r["ex"]] = any(r["outcomes"])
        if hit := look(order, right):
            (P / "stop").touch()   # the bench's script clears it when it starts: a trial the rule has ended stays ended
            if not said: print(f"{time.strftime('%T')} stop: {hit[1]} right of the first {hit[0]}, the rule asks for more than {LOOKS[hit[0]]}", flush=True)
            said = True
        time.sleep(5)


def estimate(url, lanes, ids):
    prompts, got = [v for v in json.loads(Path(ids).read_text()).values() if len(v) < 500], []

    def one(i):
        body = dict(prompt=prompts[i % len(prompts)], n_predict=200, temperature=1.0, min_p=0.005, seed=i, cache_prompt=False, ignore_eos=True)
        r = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        got.append(json.loads(urllib.request.urlopen(r, timeout=300).read())["timings"]["predicted_n"])
    t0, ts = time.time(), [threading.Thread(target=one, args=(i,)) for i in range(lanes)]
    for t in ts: t.start()
    for t in ts: t.join()
    rate = sum(got) / (time.time() - t0)
    print(f"{lanes} streams write {rate:.0f} tok/s together; at {TOKENS} tokens an exercise:",
          ", ".join(f"{n} in {n * (TOKENS / rate / SHARE + TESTS_S / lanes) / 3600:.1f} h" for n in (60, 120, 225)))


if __name__ == "__main__":
    if sys.argv[1] == "watch": watch(sys.argv[2])
    else: estimate(sys.argv[2], int(sys.argv[3]), sys.argv[4])
