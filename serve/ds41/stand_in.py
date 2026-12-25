#!/usr/bin/env python3
"""stand_in.py: what rehearse.sh puts in the place of every program in bin/. No model and no card: it takes the same arguments, opens every file
they name, wants every FNX_ setting to be one the sources know, and says what the scripts and the front end read. As sfnx it speaks the front
end's protocol (front/test_parallel.py): six slots, a sentence and a tool call a request, a token every 10 ms."""
import os, pathlib, queue, re, struct, subprocess, sys, threading, time, zlib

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


def rules(env, runs=()):   # (rehearse.sh, RULES=)
    if not (real := root / "bin/ds41_rules.real").exists(): return
    done = subprocess.run([str(real), *runs], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if done.returncode: fail(f"the Engine's rules don't take it: {done.stdout.strip()[-600:]}")
    with open("/out/real.txt", "a") as f: print(f"the Engine's rules take it: {me}, {sum(not a.startswith('@') for a in runs)} runs", file=f)


def lab():   # fnx_run MODEL lanes_decode block N RUN...
    if args[1:3] != ["lanes_decode", "block"] or not args[3].isdigit(): fail("only `lanes_decode block N RUN...` is rehearsed: " + " ".join(args)[:200])
    if (real := root / "bin/fnx_run.real").exists():   # (rehearse.sh, REAL=)
        done = subprocess.run([str(real), *args], env={**os.environ, "FNX_BDECODE_CHECK": "1", "LD_LIBRARY_PATH": str(root / "bin/lib")}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        if done.returncode or "every run could start" not in done.stdout: fail(f"the real lab does not take this line (exit code {done.returncode}): {done.stdout.strip()[-500:]}")
        with open("/out/real.txt", "a") as f: print(f"the real lab takes the line: {sum(not a.startswith('@') for a in args[4:])} runs", file=f)
    rules(os.environ, args[4:])
    n, seen, now = int(args[3]), set(os.environ), dict(os.environ)
    prompt = lambda p: [f for f in (p, f"ref/{p}.bin", f"ref/{p}") if (root / f).is_file() or pathlib.Path(f).is_file()] or fail(f"no prompt {p}")
    window = [f"FNX_DS41_{k}" for k in "RING ROUTER16 SMALL_CODE MERGE ENGRAM_SHARE SHARE SCORE_SHARE SUM_HALVES WITNESS_APART SHARED_PLANES LOADS_FIRST WEIGHTS_ONCE SHARE_ONE LEAN_ATTENTION ASK_NARROW ONE_FENCE H_INSIDE".split()]   # (src/ds41_window_option.hpp)
    for run in args[4:]:
        if not run.startswith("@"):   # what each Engine says of itself, and how a window ends that a card came to 12 s late
            on = [k for k in window if now.get(k) == ("3" if k == "FNX_DS41_RING" else "1")]
            cards = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5").split(","))
            asks = f"3 {cards - 1}" if "FNX_DS41_ASK_NARROW" in on else "0 4"   # (32/32/16/16 GB and what is left)
            print(f"ds41 window settings: {', '.join(on) or 'none'}; ring {now.get('FNX_DS41_RING') or 0}; cards {asks} ask the CPU", file=sys.stderr, flush=True)
            one = now.get("FNX_DS41_ANSWER_SUM") == "1"
            print(f"ds41 pool: answers in {1 if one else 2} part{'' if one else 's'}, {now.get('FNX_DS41_WARM') or 0} experts read ahead a layer", file=sys.stderr, flush=True)
            if now.get("FNX_DS41_LATE_CARD"):
                settings(seen)
                words = " ".join("1 0 1 1 0 0 0 0".split()[:len(os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5").split(","))])
                print(f"ds41 fault: window {now['FNX_DS41_LATE_CARD'].split(',')[1]}: the cards' error words {words}; when the 1 behind it are through {words}", file=sys.stderr, flush=True)
                print(f"lanes_decode: ticket {now['FNX_DS41_LATE_CARD'].split(',')[1]} failed with 0 of its tokens given out", file=sys.stderr, flush=True)
                ways = ("last_logits", "top_tokens", "draft_block", "commit", "commit_rows", "its commit_rows", "the next one's finish", "launch_rows")
                print("ds41 fault: asked after it:", "; ".join(w + " refuses" for w in ways), file=sys.stderr, flush=True)
                print("fnx_run: verify_rows: ds41 P2P sum timed out", file=sys.stderr, flush=True)
                sys.exit(1)
        if run.startswith("@"):
            seen.add(run[1:].split("=")[0])
            now[run[1:].split("=")[0]] = run.split("=", 1)[1]
            print("lanes_decode set", run[1:], flush=True)
        elif run.startswith("logits="):
            a = run[7:].split(",")
            if len(a) != 4: fail("logits= takes a prompt, a text, a count and an output: " + run)
            prompt(a[0]), a[1].startswith("last:") or prompt(a[1])
            if not pathlib.Path(a[3]).parent.is_dir(): fail("no folder for " + a[3])
            if not re.fullmatch(r"\d+", a[2]) or int(a[2]) > 16 or a[1].startswith("last:") and not re.fullmatch(r"last:[1-9]\d*", a[1]): fail("logits= takes whole numbers: " + run)
            places = int(a[1][5:]) if a[1].startswith("last:") else 128   # (a file as fnx_run writes them: 64 scores for each place)
            pathlib.Path(a[3]).write_bytes(b"LGR1" + struct.pack("<Iiii", 64, 1, 7, places) + bytes(520 * places - 1) + bytes([one]))   # (a sum in another order: other last bits)
            sizes = [t for t in range(1, 17) for _ in range(5)] if a[2] == "0" else [int(a[2])] * 12
            print(f"lanes_decode logits {a[3]}: {places} places, windows" + "".join(f" {t}:{sizes.count(t)}" for t in sorted(set(sizes))), flush=True)
        elif run.startswith("bulk="):
            prompt(run[5:])
            what = {"1": ", rows shed against none", "2": ", whole chunks against whole ones", "3": ", stopped, parked and read on against at once"}.get(now.get("FNX_DS41_BULK_AGAINST"), " against windows")
            print(f"ds41 bulk{what}, 1 rows: a rehearsal", flush=True)
        elif run.startswith("line="):
            for p in run[5:].split(","): prompt(p)
            if now.get("FNX_DS41_READ_LINE") not in ("1", "2"): fail("line= without FNX_DS41_READ_LINE=1 or 2")
            print(f"lanes_decode {run}: in line, 1 of them behind another: 1 ms with their first words, 0 windows beside them, the longest 0 ms; the same bits and first words", flush=True)
        elif run.startswith("parked="):
            prompt(run[7:])
            print("lanes_decode ds41 parked and brought back, 1 rows, the draft's on card 0: the same bits", flush=True)
        elif run.startswith("turns="):
            a = run[6:].split(",")
            if len(a) < 4 or not a[2].isdigit(): fail("turns= takes tokens, cuts, a count and arms: " + run)
            prompt(a[0])
            if not pathlib.Path(a[1]).is_file(): fail("no cuts " + a[1])
            reads = [[int(x) for x in line.split()] for line in pathlib.Path(a[1]).read_text().splitlines() if line.strip()]
            print(f"turns {a[0]}: {reads[0][1]} tokens read in 1.0 s")
            for t, (held, to) in enumerate(reads[1:], 1):   # (each arm 5% shorter than the one before it)
                print(f"turns {t}: {to - held} rows at {held}, ms: " + " | ".join(" ".join([f"{1000 * (1 - .05 * i):.0f}"] * int(a[2])) for i in range(len(a[3:]))) + "; KL:" + " 0e+00" * len(a[3:]))
            for i, arm in enumerate(a[3:]):
                for x in arm.split("+") if arm != "-" else []:
                    if x == "moved" and arm.startswith(x) or arm == "direct": continue
                    if not re.fullmatch(r"FNX_DS41_BULK_[A-Z0-9_]+=[^=]*", x): fail("no arm: " + arm)
                    seen.add(x.split("=")[0])
                if now.get("FNX_TURNS_TABLE"):   # read_gate.py's: two reads, three tokens behind each, every answer as good as the next
                    with open(now["FNX_TURNS_TABLE"], "a") as t:
                        if not i: print("# a rehearsal", *(f"# arm {k} {x}" for k, x in enumerate(a[3:])), "# reads 3 3", sep="\n", file=t)
                        for turn, rows in (1, 190), (2, 2300):
                            for j in range(3): print(turn, rows, 1000, j, i, 0, 1.0, 0.5, 7, 1.0, *(1e-3 * (k != i and {arm, x} != {"-", "direct"}) for k, x in enumerate(a[3:])), file=t)
                print(f"turns arm 0 {arm}: 190.0 rows a read, median 600.0 ms, mean 600.0", flush=True)
            if now.get("FNX_TURNS_TABLE"):
                with open(now["FNX_TURNS_TABLE"], "a") as t: print("# end", file=t)
        else:
            lanes = re.split("[,>]", run)   # ">": read while the ones before it decode
            for p in lanes: prompt(p)
            if now.get("FNX_BDECODE_BITS") == "1":
                for i, p in enumerate(lanes): print(f"lanes_decode bits lane={i}: {zlib.crc32(repr((p, now.get('FNX_DS41_BULK_BESIDE'))).encode()):016x}", flush=True)
            if leave := now.get("FNX_BDECODE_LEAVE_MIB"): print("lanes_decode: the cards are full,", " / ".join([leave] * 6), "MiB free", flush=True)
            # (tools/fnx_run.cpp's lines in its order: with streams that take turns it has one of its own, and none for the windows that every stream was in)
            groups, limit = min(int(now.get("FNX_PIPE_GROUPS") or 1), len(lanes)), now.get("FNX_DS41_GRAPH_LIMIT")
            if now.get("FNX_DS41_BULK_ROWS") == "0" and now.get("FNX_DS41_PROMPT_ROWS") == "32": print("ds41 prompt pipeline: full_windows=70 width=32 successors=69 tail=23", file=sys.stderr, flush=True)
            if ">" in run: print(f"lanes_decode {run}: lane 1's 13584 tokens read in 6000 ms; beside it {9 if now.get('FNX_DS41_BULK_BESIDE') else 0} windows, 30 tokens, 5.0 a second", flush=True)
            each = [t for t in range(max(len(lanes) // groups, 1), min(6 * len(lanes) // groups, 16) + 1)] * 2   # a stream's windows have up to six rows, one of several sixteen at most
            if groups > 1:
                print(f"lanes_decode {run} ({len(lanes)} lanes, {groups} groups interleaved): prompts read in 1.0 s; every lane in: 50.0 tok/s ({n} tokens in 4000 ms); overall {n * len(lanes)} tokens in "
                      f"4100 ms, 50.0 tok/s, {len(each)} windows, {sum(each) / len(each):.2f} rows a window, 25.00 ms a window waiting for results, 5.00 ms a window drafting/planning, 10.000 cycle ms per token, "
                      "drafts 1 of 2", flush=True)
            else:
                print(f"lanes_decode {run} ({len(lanes)} lanes): prompts read in 1.0 s; every lane in: 50.0 tok/s, {sum(each) / len(each):.2f} rows and 50.00 ms a window ({len(each)} windows); overall "
                      f"{n * len(lanes)} tokens, 50.0 tok/s, {len(each)} windows, 50.00 ms a window (verify 45.00), 2.50 tokens a lane a window, drafts 1 of 2", flush=True)
                print(f"lanes_decode {run} ({len(lanes)} lanes): every lane in, a window: verify 45.00 ms, drafting 5.00 ms (1.00 draft-layer calls), the rest 0.00 ms; graph captures in 0 of {len(each)} "
                      "windows, 0.00 ms each", flush=True)
            if (now.get("FNX_DS41_CARD_DRAFT_WRONG") or "0").startswith("-"): each[-1] += 1   # (rings left spoilt: another window)
            if now.get("FNX_BDECODE_TIMES") in ("1", "2"): print(f"lanes_decode times {run}:" + "".join(f" {t}:50.00" for t in each), flush=True)
            print(f"lanes_decode {run} ({len(lanes)} lanes, {groups} group{'s' if groups > 1 else ''}): 0 graphs captured, 0 ms of 4000", flush=True)
            print(f"lanes_decode {run}: {int(bool(limit))} graphs refused on a card behind the first, {int(limit not in (None, '', '0'))} dropped for room, {int(limit == '0')} windows without one, "
                  f"ring tags begun again {int(bool(now.get('FNX_DS41_RING_TAGS')))} times", flush=True)
            reports = now.get("FNX_BDECODE_REPORT") == "1" or int(now.get("FNX_DS41_CPU_TRACE_CALLS") or 0) > 0   # (a lab that reads these lines has to ask for them: without, fnx_run prints none)
            if reports:
                print("ds41 cpu tier swaps=0 L0 hit=90.000% cpu_exposed_ms=10.000 L1 hit=90.000% cpu_exposed_ms=20.000", file=sys.stderr, flush=True)
                read = globals()["read"] = globals().get("read", 0) + 1000
                print(f"ds41_warm_v1 experts=3 read_mib={read}", file=sys.stderr, flush=True)
            if reports and now.get("FNX_DS41_CARD_DRAFT") in ("1", "2"):
                print(f"ds41_card_draft_v1 windows={len(each)} lanes={len(each)} taken={len(each) - 1} otherwise={int(now.get('FNX_DS41_CARD_DRAFT_WRONG') not in (None, '', '0'))} ended=1", file=sys.stderr, flush=True)
            if now.get("FNX_BDECODE_IDS") == "1":
                for i, p in enumerate(lanes): print(f"lanes_decode ids lane={i}:" + "".join(f" {(sum(map(ord, p)) * 7 + k * 31) % 1000}" for k in range(n)), flush=True)
            if now.get("FNX_DS41_ADAPT_CHECK") and now.get("FNX_DS41_ADAPT") == "1":
                print("ds41 adapt: 20 card slices in VRAM and 32 in RAM of 8 of the 8 experts moved, all as in the file", flush=True)
            if now.get("FNX_BDECODE_LEAVE_MIB"): print(f"lanes_decode {run}: 0 buffers and graphs made on the full cards, 1000 before, 16 MiB free after it", flush=True)
    settings(seen)
    sys.exit(int(os.environ.get("STAND_IN_RC", 0)))   # (a test's: a lab that has done all of its work and fails)


def serve():
    if "--serve" not in args: fail("sfnx runs as --serve")   # (the front end adds it by itself)
    for a in ("--batch", "--native", "--max-context"):
        if a not in args: fail("started without " + a)
    settings(os.environ)
    rules(now := dict(os.environ))
    if (real := root / "bin/sfnx.real").exists():   # (rehearse.sh, REAL_SERVER=)
        done = subprocess.run([str(real), *args], env={**os.environ, "LD_LIBRARY_PATH": str(root / "bin/lib")}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=120)
        why = done.stdout.strip().splitlines()[-1:] or ["nothing"]
        if done.returncode != 1 or "ERR " not in done.stdout: fail(f"the real server does not start like this (exit code {done.returncode}): {why[0][-400:]}")   # (2: its arguments or settings; 1 with ERR: the load, which has no model here)
        with open("/out/real.txt", "a") as f: print(f"the real server takes its arguments and settings, and gets to the load: {why[0][-200:]}", file=f)
    if (fake := root / "bin/sfnx.fake").exists():   # (rehearse.sh, SERVER=)
        with open("/out/real.txt", "a") as f: print("from here on the real server's code with a simulated engine", file=f)
        os.execv(str(fake), [str(fake), *args])
    slots = int(args[args.index("--batch") + 1])
    lines, step = queue.Queue(), 0.01

    def read():
        for line in sys.stdin:
            if line.strip() != "STOP": lines.put(line.strip())
        lines.put(None)
    threading.Thread(target=read, daemon=True).start()
    say = lambda s: print(s, flush=True)
    say(f"INFO engine=0.1.39 batch_slots={slots} turn=128803")
    say("READY 262144 stop")
    text = [43, 759, 1733, 270, 108639, 2894, 339, 30, 128825, 10699, 1018, 30, 128825, 34756, 2329, 1281, 1795, 19086, 3816, 30, 128825, 10767, 2329, 1281, 9860, 4, 3418, 1281, 11476, 3320, 24483, 17, 63063, 4731, 3234,
            47197, 1718, 128825, 10767, 1018, 30, 128825, 10767, 2329, 1281, 39673, 4, 3418, 1281, 19836, 3320, 4870, 1718, 128825, 10767, 1018, 1718, 128825, 34756, 1018, 1718, 128825, 10699, 32]
    lanes, active = [], {}   # what each lane holds: a prompt and the reply to it but its last token
    shared = lambda a, b: next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

    def begin(ids):   # how many of its tokens a lane held already: all of the lane, or none
        best = max(lanes, key=lambda h: shared(h, ids), default=[])
        held = shared(best, ids)
        if best and held == len(best): lanes.remove(best)
        elif held > 64: print(f"stand-in: {held} of a lane's {len(best)} tokens shared, then {ids[held:held + 8]} for {best[held:held + 8]}", file=sys.stderr, flush=True)
        lanes.append(ids + text)
        return held if held == len(best) else 0
    while True:
        try: line = lines.get(timeout=step if active else None)
        except queue.Empty: line = ""
        if line is None or line == "QUIT": return
        f = line.split()
        if f and f[0] == "SET":   # (a lab's word between two phases)
            name, value = f[1].split("=", 1)
            now.pop(name, None) if not value else now.update({name: value})
            rules(now), say(line)
        elif f and f[0] == "BSTOP" and int(f[1]) in active: active[int(f[1])][1] = 0
        elif f and f[0] in ("GEN", "BGEN"):
            slot, cap, ids = (int(f[1]) if f[0] == "BGEN" else None), int(f[2 if f[0] == "BGEN" else 1]), [int(i) for i in f[-1].split(",")]
            held, left = begin(ids), text + [1]
            if slot is not None and os.environ.get("FNX_DS41_DRAFT_FIRST") == "1":   # its first token comes with the slot's others
                say(f"DONE 0 {len(ids)} 5.0 0.0 length 0 0 {held}")
                active[slot] = [left, cap, 0]
                say(f"BADM {slot} 1")
                continue
            say(f"T {left.pop(0)}")
            if slot is None:
                for t in left:
                    time.sleep(step)
                    say(f"T {t}")
                say(f"DONE {1 + len(left)} {len(ids)} 5.0 400.0 stop 0 0 {held}")
            else:
                say(f"DONE 1 {len(ids)} 5.0 10.0 length 0 0 {held}")
                say(f"BADM {slot} 1")
                active[slot] = [left, cap, 1]
        if active:
            time.sleep(step)
            for b in sorted(active):
                left, cap, n = active[b]
                t, n = left.pop(0) if left else 1, n + 1
                say(f"BT {b} {t}")
                if t != 1 and n < cap: active[b] = [left, cap, n]
                else:
                    say(f"BDONE {b} {n} {'stop' if t == 1 else 'length'} 1.0 0 0 {n}")
                    del active[b]


if me == "sfnx": serve()
elif me == "fnx_run": lab()
else:
    settings(os.environ)
    print(f"{me}: a rehearsal, {' '.join(args)}"[:300])
    source = root / "tools" / f"{me}.cu"   # a verdict for each part where the test has them, and its own; with the count of what it compared, where the test tells it
    source = source.read_text(errors="replace") if source.is_file() else ""
    for part in re.findall(r'\bpart\("(\w+)"', source): print(f"{me} {part}: PASS (3 checks)")
    print(f"{me}: 9 checks, 0 failed" if " checks, %d failed" in source else f"{me}: PASS (9 checks)" if "PASS (" in source else f"{me}: PASS")
