#!/usr/bin/env python3
"""stand_in.py: what rehearse.sh puts in the place of every program in bin/. No model and no card: it takes the same arguments, opens every file
they name, wants every FNX_ setting to be one the sources know, and says what the scripts and the front end read. As sfnx it speaks the front
end's protocol (front/test_parallel.py): six slots, a sentence and a tool call a request, a token every 10 ms."""
import hashlib, os, pathlib, queue, re, signal, sys, threading, time

me, args = pathlib.Path(sys.argv[0]).name, sys.argv[1:]
root = pathlib.Path(sys.argv[0]).absolute().parent.parent


def fail(why):
    print(f"stand-in {me}: {why}", file=sys.stderr, flush=True)
    sys.exit(97)


def known():
    names = set()
    for top in ("src", "tools", "front", "serve/ds41"):
        for f in (root / top).rglob("*"):
            if f.suffix in (".hpp", ".cpp", ".cu", ".cuh", ".inc", ".py", ".sh") and f.is_file() and f.name != "stand_in.py":
                names |= set(re.findall(r"\bFNX_[A-Z0-9_]+", f.read_text(errors="replace")))
    return names


def settings(names):
    unknown = sorted(n for n in names if n.startswith("FNX_") and n not in known())
    if unknown: fail("no such setting: " + ", ".join(unknown))


def lab():   # fnx_run MODEL lanes_decode block N RUN...
    if args[1:3] != ["lanes_decode", "block"] or not args[3].isdigit(): fail("only `lanes_decode block N RUN...` is rehearsed: " + " ".join(args)[:200])
    n, seen, now, moved, flipped = int(args[3]), set(os.environ), dict(os.environ), 0, 0   # moved: how many experts lie elsewhere than the load put them; flipped: how many moves there have been
    def put_back():   # what an Engine does with them when it is made
        nonlocal moved, flipped
        if now.get("FNX_DS41_ADAPT_RESET") == "1": moved, flipped = 0, flipped + moved
    prompt = lambda p: [f for f in (p, f"ref/{p}.bin", f"ref/{p}") if (root / f).is_file() or pathlib.Path(f).is_file()] or fail(f"no prompt {p}"); refused = False
    def taken(run):   # beside what the served profile has, the engine takes other chunks than 4,096 rows only for a lab: FNX_DS41_WINDOW_FAST=2 (src/ds41_sets.hpp). It says so and goes on with the next run
        nonlocal refused
        if now.get("FNX_DS41_H_INSIDE") != "1" or now.get("FNX_DS41_WINDOW_FAST") == "2" or now.get("FNX_DS41_BULK_ROWS") == "4096": return True
        print(f"lanes_decode {run} FAILED: in chunks of FNX_DS41_BULK_ROWS=4096: a server gets them so or not at all (FNX_DS41_WINDOW_FAST=2 takes others, for a lab)", flush=True); refused = True; return False
    for run in args[4:]:
        if run.startswith("@"):
            seen.add(run[1:].split("=")[0])
            now[run[1:].split("=")[0]] = run.split("=", 1)[1]
            print("lanes_decode set", run[1:], flush=True)
        elif run.startswith("logits="):
            a = run[7:].split(",")
            if len(a) != 4: fail("logits= takes a prompt, a text, a count and an output: " + run)
            prompt(a[0]), re.fullmatch(r"last:[1-9][0-9]*", a[1]) or prompt(a[1])   # last:N: the prompt's own last N tokens
            if not pathlib.Path(a[3]).parent.is_dir(): fail("no folder for " + a[3])
            print("lanes_decode logits", a[3], flush=True)
        elif run.startswith("bulk="):
            prompt(run[5:])
            what = {"1": ", rows shed against none", "2": ", whole chunks against whole ones", "3": ", stopped, parked and read on against at once"}.get(now.get("FNX_DS41_BULK_AGAINST"), " against windows")
            print(f"ds41 bulk{what}, 1 rows: a rehearsal", flush=True)
        elif run.startswith("parked="):
            prompt(run[7:])
            print("lanes_decode ds41 parked and brought back, 1 rows, the draft's on card 0: the same bits", flush=True)
        elif run.startswith("turns="):
            if not taken(run): continue
            put_back()
            a = run[6:].split(",")
            if len(a) < 4 or not a[2].isdigit(): fail("turns= takes tokens, cuts, a count and arms: " + run)
            prompt(a[0])
            if not pathlib.Path(a[1]).is_file(): fail("no cuts " + a[1])
            print(f"turns {a[0]}: {pathlib.Path(a[1]).read_text().split()[1]} tokens read in 1.0 s", flush=True)   # (the cuts' first line: nothing held, so much read at once)
            for i, arm in enumerate(a[3:]):
                for x in arm.split("+") if arm != "-" else []:
                    if x == "moved" and arm.startswith(x) or arm == "direct": continue
                    if not re.fullmatch(r"FNX_DS41_BULK_[A-Z0-9_]+=[^=]*", x): fail("no arm: " + arm)
                    seen.add(x.split("=")[0])
                if now.get("FNX_TURNS_TABLE"):   # for read_gate.py, whole_judge.py and answers_judge.py: the reads that the cuts name, so many words behind each, every answer as good as the next
                    reads, words = [tuple(map(int, l.split())) for l in pathlib.Path(a[1]).read_text().splitlines()][1:], int(now.get("FNX_TURNS_FORCED") or 1)
                    with open(now["FNX_TURNS_TABLE"], "a") as t:
                        if not i: print("# a rehearsal", *(f"# arm {k} {x}" for k, x in enumerate(a[3:])), "# reads" + f" {words}" * len(reads), sep="\n", file=t)
                        for turn, (held, to) in enumerate(reads, 1):
                            for j in range(words): print(turn, to - held, held, j, i, 0, 1.0 + 1e-3 * j * (now.get("FNX_DS41_BULK_SUM32") == "1") + 2e-4 * (1, -1)[j % 2] * bool(moved) + 1e-4 * (-1, 1)[j % 2] * (now.get("FNX_DS41_BULK_ROWS") == "2048"), 0.5, 7, 1.0, *(1e-3 * (k != i and {arm, x} != {"-", "direct"}) for k, x in enumerate(a[3:])), file=t)
                print(f"turns arm 0 {arm}: 190.0 rows a read, median 600.0 ms, mean 600.0", flush=True)
            print("turns 1: 190 rows at 1000, ms: 600\nturns 2: 2300 rows at 2000, ms: 1800", flush=True)
            if now.get("FNX_TURNS_TABLE"):
                with open(now["FNX_TURNS_TABLE"], "a") as t: print("# end", file=t)
        else:
            lanes = re.split("[,>]", run)   # ">": read while the ones before it decode
            if not taken(run): continue
            put_back(); on = now.get("FNX_DS41_ADAPT") == "1"
            if on: moved, flipped = moved + 100, flipped + 100
            if int(now.get("FNX_DS41_CPU_TRACE_CALLS") or 0): print(f"ds41_adapt_v1 on={int(on)} started={flipped} flipped={flipped} late=0 late_ms=0.0 copy_thread_ms=0", file=sys.stderr, flush=True)   # (only then, as the lab)
            for p in lanes: prompt(p)
            if leave := now.get("FNX_BDECODE_LEAVE_MIB"): print("lanes_decode: the cards are full,", " / ".join([leave] * 6), "MiB free", flush=True)
            print(f"lanes_decode {run} ({len(lanes)} lanes): prompts read in 1.0 s; every lane in: 50.0 tok/s, 3.00 rows and 50.00 ms a window (10 windows); overall {n * len(lanes)} tokens, 50.0 tok/s, 10 windows, "
                  "50.00 ms a window (verify 45.00), 2.50 tokens a lane a window, drafts 1 of 2", flush=True)
            print(f"lanes_decode {run} ({len(lanes)} lanes): every lane in, a window: verify 45.00 ms, drafting 5.00 ms (1.00 draft-layer calls), the rest 0.00 ms; graph captures in 0 of 10 windows, 0.00 ms each", flush=True)
            if now.get("FNX_BDECODE_TIMES") == "1": print(f"lanes_decode times {run}:" + " 3:50.00" * 10, flush=True)
            if now.get("FNX_DS41_BUSY") == "1": print(f"lanes_decode busy {run}: stage 0 compute 38% wait-cpu 4% draft 0% wait-other-stage 40% idle 18%; stage 1 compute 38% wait-cpu 3% draft 15% wait-other-stage 41% idle 3%; "
                                                     "cpu pool busy 28% of 500 ms; windows 10, a pass 18.0 and 18.0 ms", flush=True)
            limit = now.get("FNX_DS41_GRAPH_LIMIT")
            print(f"lanes_decode {run}: {int(bool(limit))} graphs refused on a card behind the first, {int(limit not in (None, '', '0'))} dropped for room, {int(limit == '0')} windows without one, "
                  f"ring tags begun again {int(bool(now.get('FNX_DS41_RING_TAGS')))} times", flush=True)
            if now.get("FNX_BDECODE_IDS") == "1":
                for i, p in enumerate(lanes): print(f"lanes_decode ids lane={i}:" + "".join(f" {(sum(map(ord, p)) * 7 + k * 31) % 1000}" for k in range(n)), flush=True)
            if now.get("FNX_BDECODE_LEAVE_MIB"): print(f"lanes_decode {run}: 0 buffers and graphs made on the full cards, 1000 before, 16 MiB free after it", flush=True)
    settings(seen)
    if refused: sys.exit(3)


THOUGHT = [43, 759, 1733, 270, 108639, 2894, 339, 128822]   # a sentence, </think>


class Fixed:   # fixed replies as the lab build has them (FNX_REPLIES_OUT writes them, FNX_REPLIES_IN plays them), with its five log lines. Here every prompt gets the same reply anyway: what counts is the file, its checksum, and a line a request
    def __init__(self):
        self.out, src = os.environ.get("FNX_REPLIES_OUT"), os.environ.get("FNX_REPLIES_IN"); self.file, self.of, self.hits, self.tokens, self.lost = {}, src, 0, 0, 0
        if src:
            raw = pathlib.Path(src).read_bytes(); self.file = {l.split()[0]: int(l.split()[1]) for l in raw.decode().splitlines()}
            self.log(f"fixed replies: {len(self.file)} replies, {sum(self.file.values())} tokens, checksum {hashlib.sha256(raw).hexdigest()[:16]}")

    def log(self, line): print("sfnx:", line, file=sys.stderr, flush=True)

    def reply(self, slot, ids, n, how="stop"):
        if not (self.out or self.of): return
        h = 0xcbf29ce484222325
        for t in ids:
            for b in t.to_bytes(4, "little"): h = ((h ^ b) * 0x100000001b3) & (2**64 - 1)
        key = f"{h:016x}"; self.tokens += n
        if self.out: self.file[key] = n; self.log(f"slot {slot} reply written: {n} tokens, prompt {len(ids)} tokens, key {key}")
        elif self.file.get(key) == n: self.hits += 1; self.log(f"slot {slot} reply from the file: {n} tokens, prompt {len(ids)} tokens, key {key}")
        else: self.lost += 1

    def end(self):
        n = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")); self.log("VRAM free at its lowest " + " / ".join(["420"] * n) + " MiB")
        if self.out: pathlib.Path(self.out).write_text("".join(f"{k} {n} stop {','.join(['7'] * n)}\n" for k, n in self.file.items())); self.log(f"fixed replies written: {len(self.file)} replies, {self.tokens} tokens; cancelled: 0")
        elif self.of: self.log(f"replies from the file: {self.hits} of {self.hits + self.lost} requests, {self.tokens} tokens; not in it: {self.lost}")


def serve():
    for a in ("--batch", "--native", "--max-context"):
        if a not in args: fail("started without " + a)
    settings(os.environ)
    slots = int(args[args.index("--batch") + 1])
    lines, step = queue.Queue(), 0.01

    def read():
        for line in sys.stdin:
            if line.strip() != "STOP": lines.put(line.strip())
        lines.put(None)
    threading.Thread(target=read, daemon=True).start()
    say = lambda s: print(s, flush=True)
    say(f"INFO engine=0.1.39 batch_slots={slots} turn={248045 if '--mtp' in args else 128803}")   # Flash-Next's (it has a draft layer's files), else DeepSeek's
    say("READY 262144 stop")
    text = [43, 759, 1733, 270, 108639, 2894, 339, 30, 128825, 10699, 1018, 30, 128825, 34756, 2329, 1281, 1795, 19086, 3816, 30, 128825, 10767, 2329, 1281, 9860, 4, 3418, 1281, 11476, 3320, 24483, 17, 63063, 4731, 3234,
            47197, 1718, 128825, 10767, 1018, 30, 128825, 10767, 2329, 1281, 39673, 4, 3418, 1281, 19836, 3320, 4870, 1718, 128825, 10767, 1018, 1718, 128825, 34756, 1018, 1718, 128825, 10699, 32]
    lanes, active, fixed = [], {}, Fixed()   # what each lane holds: a prompt and the reply to it but its last token
    signal.signal(signal.SIGTERM, lambda *_: (fixed.end(), os._exit(0)))
    shared = lambda a, b: next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

    def begin(ids):   # how many of its tokens a lane held already: all of the lane, or none
        best = max(lanes, key=lambda h: shared(h, ids), default=[])
        held = shared(best, ids)
        if best and held == len(best): lanes.remove(best)
        elif held > 64: print(f"stand-in: {held} of a lane's {len(best)} tokens shared, then {ids[held:held + 8]} for {best[held:held + 8]}", file=sys.stderr, flush=True)
        lanes.append(ids + (THOUGHT if ids[-1] == 128821 else []) + text)
        return held if held == len(best) else 0
    while True:
        try: line = lines.get(timeout=step if active else None)
        except queue.Empty: line = ""
        if line is None or line == "QUIT": fixed.end(); return
        f = line.split()
        if f and f[0] == "BSTOP" and int(f[1]) in active: active[int(f[1])][1] = 0
        elif f and f[0] in ("GEN", "BGEN"):
            slot, cap, ids = (int(f[1]) if f[0] == "BGEN" else None), int(f[2 if f[0] == "BGEN" else 1]), [int(i) for i in f[-1].split(",")]
            held, left = begin(ids), (THOUGHT if ids[-1] == 128821 else []) + text + [1]   # <think> ends the prompt: it thinks first
            say(f"T {left.pop(0)}")
            if slot is None:
                for t in left:
                    time.sleep(step)
                    say(f"T {t}")
                say(f"DONE {1 + len(left)} {len(ids)} 5.0 400.0 stop 0 0 {held}"); fixed.reply(0, ids, 1 + len(left))
            else:
                say(f"DONE 1 {len(ids)} 5.0 10.0 length 0 0 {held}")
                say(f"BADM {slot} 1")
                active[slot] = [left, cap, 1, ids]
        if active:
            time.sleep(step)
            for b in sorted(active):
                left, cap, n, ids = active[b]
                t, n = left.pop(0) if left else 1, n + 1
                say(f"BT {b} {t}")
                if t != 1 and n < cap: active[b] = [left, cap, n, ids]
                else:
                    say(f"BDONE {b} {n} {'stop' if t == 1 else 'length'} 1.0 0 0 {n}"); fixed.reply(b, ids, n, "stop" if t == 1 else "length")
                    del active[b]


if me.startswith("sfnx_stage"):   # the second process of a service in two: there until its end
    settings(os.environ)
    signal.pause()
elif me.startswith("sfnx"): serve()   # (sfnx_r3 and its like: a build kept under a name of its own)
elif me == "fnx_run": lab()
else:
    settings(os.environ)
    print(f"{me}: a rehearsal, {' '.join(args)}"[:300])
