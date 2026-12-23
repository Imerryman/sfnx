#!/usr/bin/env python3
"""Flash-Next's layouts side by side over the engine's own line protocol (tools/sfnx.cpp), no front end between.

    bench.py PLAN[,PLAN...] [--only LAYOUT,...] [--tests TEST,...]

PLAN: plans/PLAN.json beside this file: {"order": [layout, ...], "layouts": {name: {...}}, "tests": [...]}, the plans one
after another in one hold of the cards. An entry of the order may name its own tests ("six:solo,short"). A layout:
  cards   4 (one process on GPUs 0-3), 6 (GPUs 0-3, then bin/sfnx_stage_f2 on 4-5) or 8 (bin/sfnx_stage_f4 on 4-7);
          gpus, gpus2: other lists
  split   two processes: the first layer of the second (34)
  env, env2          settings on top of BASE for the first and the second process
  cpus, cpus2        their cores ("" : all; the second's default is its socket's 18-26,54-62)
  bin, bin2          other binaries than bin/sfnx, bin/sfnx_stage_f2
  args    more engine arguments (a flag given here replaces BASE_ARGS' own; null: a flag without a value)
  tests   this layout's own list
  serve   a config of the tree's serve/ (sfnx-6card.json): cards, split, settings and engine arguments as it has them, in
          place of BASE and BASE_ARGS; what else the layout names goes on top
  engines several engines of this one kind, loaded and at work at the same time: a list of what each has of its own
          ([{"gpus": "0,1,2,3", "cpus": "0-17,36-53"}, {"gpus": "4,5,6,7", "cpus": "18-35,54-71"}]); for the both_ tests, which share
          their requests out evenly between a layout's engines, be it one or two
  front   true: the front end over it, clients that leave and engines that die (service.py)
  replay  captured agent sessions through the front end (replay.py; host.env's replay folder)
  prof    true: both processes under nsys (host.env's), every kernel of every card with its times, into LAYOUT.N.first and
          .last.nsys-rep (window.py reads them; slower by the tracing)
  tool    a command of the tree in the server's place ("bin/fnx_run MODEL ahead ref/code1.bin 64 600"; MODEL, DRAFT and
          VOCAB are filled in): it runs to its end, its words the result; nodraft: the last stage without the draft layer; draft: its files, in the tree; vocab: the tokens it may propose, a file of the tree
          (fnx_run logits has none)
  ends    the exit codes a tool's processes should have where they are not 0 ({"last": 1})
Each layout of the order is a fresh load, so a layout named twice is a repeat; ABBA orders cancel a drift. Everything
goes to /out: results.jsonl (one test a line), tokens.jsonl (what each request answered), the processes' logs.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import random
import re
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("SIX_OUT", "/out"))
TREE = Path(os.environ.get("SIX_TREE", "/tree"))
MODEL, DRAFT = os.environ["SIX_MODEL"], os.environ["SIX_DRAFT"]   # host.env's, through run.sh
VOCAB = "data/draft_vocab_en.bin"
PIPE = "/dev/shm/sfnx-six"
# prod's settings (the four-card service's), both processes
BASE = dict(FNX_NGRAM="disk", FNX_MTP_EXPERTS="q2_0", FNX_PF_PASS="2", FNX_FF_BLOCKS="auto", FNX_PAR_LAUNCH="1", FNX_DRAFT_GRAPHS="1",
            FNX_EXPERT_PROFILE=str(TREE / "data/expert-routes.bin"), LD_LIBRARY_PATH="/usr/local/cuda/bin:/usr/local/cuda/lib64",
            CUDA_DEVICE_ORDER="PCI_BUS_ID", HOME="/tmp", PATH="/usr/local/cuda/bin:/usr/bin:/bin", LANG="C.UTF-8")
BASE_ARGS = {"--max-context": "262144", "--spec": "6", "--lookup": "15", "--conversation-cache-mib": "24576", "--batch": "6"}
PROD_SAMPLING = dict(temperature=0.6, top_p=0.95, penalty_present=1.0)
t_zero = time.monotonic()


def log(*a):
    print(f"{time.monotonic() - t_zero:8.1f}", *a, flush=True)


def cpu_set(text):
    out = set()
    for part in filter(None, text.split(",")):
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def prompt(name):
    raw = (TREE / "ref" / f"{name}.bin").read_bytes()
    n, = struct.unpack_from("<I", raw)
    count, = struct.unpack_from("<q", raw, 8 + n)
    return [int(x) for x in struct.unpack_from(f"<{count}f", raw, 16 + n)]


TAIL = [248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]   # <|im_end|>, the assistant's turn, thinking closed
USER = [248045, 846, 198]                                            # <|im_start|>user


def cut(n, at, source="long164"):
    """A prompt of n tokens: a user turn around the source's tokens from `at`."""
    body = prompt(source)[3:-9]
    size = n - len(USER) - len(TAIL)
    if size < 1 or at + size > len(body):
        raise ValueError(f"cut({n}, {at}, {source}): {len(body)} tokens there")
    return USER + body[at:at + size] + TAIL


def served(spec):
    """A layout that names a service config, with what that says filled in (its files' paths are this box's, not its own)."""
    if "serve" not in spec:
        return spec
    cfg = json.loads((TREE / "serve" / spec["serve"]).read_text())
    stage, a = cfg.get("stage", {}), cfg["args"]
    args = {k: v for k, v in zip(a[::2], a[1::2]) if k not in ("--native", "--mtp", "--draft-vocab")}
    full = {k: str(TREE / v) if k == "FNX_EXPERT_PROFILE" else v for k, v in cfg["env"].items()}
    last = {k: str(TREE / v) if k == "FNX_EXPERT_PROFILE" else v for k, v in stage.get("env", {}).items()}
    return {**spec, "cards": len(cfg["gpu"]) + len(stage.get("gpu", [])), "split": spec.get("split", stage.get("split")), "cpus2": stage.get("cpus", ""),
            "args": {**args, **spec.get("args", {})}, "env": {**full, **spec.get("env", {})}, "env2": {**last, **spec.get("env2", {})}}


def front_config(label, spec):
    """The layout as a front end's config (docs/config.md)."""
    last, args = spec.get("cards", 4) - 4, {**BASE_ARGS, **spec.get("args", {})}
    own = {} if "serve" in spec else {k: v for k, v in BASE.items() if k.startswith("FNX_")}
    files = ["--native", MODEL, "--mtp", str(TREE / spec["draft"]) if "draft" in spec else DRAFT, "--draft-vocab", spec.get("vocab", VOCAB)]
    cfg = dict(exe=spec.get("bin", "bin/sfnx"), args=files + [x for kv in args.items() for x in kv if x is not None], cwd=str(TREE), env={**own, **spec.get("env", {})},
               gpu=[0, 1, 2, 3], log=str(OUT / f"{label}.engine.log"), lib_dirs=["/usr/local/cuda/bin", "/usr/local/cuda/lib64"],
               tokenizer="data/tokenizer", model_name="qfn", host="127.0.0.1", port=18290, giveway_new_tokens=True)
    if last:
        cfg["stage"] = dict(exe=spec.get("bin2", f"bin/sfnx_stage_f{last}"), gpu=list(range(4, 4 + last)), split=spec.get("split", 34), args=files,
                            env={**own, **spec.get("env2", {})}, cpus=spec.get("cpus2", "18-26,54-62"))
    return cfg


class Engine:
    def __init__(self, label, spec):
        self.label, self.spec, self.lines, self.procs, self.logs = label, spec, queue.Queue(), [], {}
        last = spec.get("cards", 4) - 4   # the second process's cards
        draft, vocab = str(TREE / spec["draft"]) if "draft" in spec else DRAFT, spec.get("vocab", VOCAB)
        base = {k: v for k, v in BASE.items() if "serve" not in spec or not k.startswith("FNX_")}
        env = {**base, "CUDA_VISIBLE_DEVICES": spec.get("gpus", "0,1,2,3"), **spec.get("env", {})}
        args = {**BASE_ARGS, **spec.get("args", {})}
        if spec.get("rec"):
            env["FNX_REC"] = str(OUT / f"{label}.first.rec")
        self.t_start = time.monotonic()
        if last:
            split = str(spec.get("split", 34))
            pair = dict(FNX_PIPE_SHM=PIPE, FNX_PIPE_ID=str(time.time_ns()), FNX_MAX_CTX=args["--max-context"], FNX_LANES=args["--batch"])
            env |= pair | {"FNX_LAYERS": f"0,{split}"}
            env2 = {**base, "CUDA_VISIBLE_DEVICES": spec.get("gpus2", ",".join(map(str, range(4, 4 + last)))), **spec.get("env2", {}), **pair, "FNX_LAYERS": f"{split},48"}
            if spec.get("rec"):
                env2["FNX_REC"] = str(OUT / f"{label}.last.rec")
            if os.path.exists(PIPE):
                os.unlink(PIPE)
            self.spawn("last", [str(TREE / spec.get("bin2", f"bin/sfnx_stage_f{last}")), MODEL] + (["none"] if spec.get("nodraft") else [draft, vocab]), env2, spec.get("cpus2", "18-26,54-62"))
        if "tool" in spec:
            exe, *rest = spec["tool"].split()
            env |= dict(FNX_MAX_CTX=args["--max-context"], FNX_LANES=args["--batch"])
            self.p = self.spawn("first", [str(TREE / exe)] + [dict(MODEL=MODEL, DRAFT=draft, VOCAB=vocab).get(x, x) for x in rest], env, spec.get("cpus", ""), stdout=subprocess.PIPE)
            return
        cmd = [str(TREE / spec.get("bin", "bin/sfnx")), "--serve", "--native", MODEL, "--mtp", draft, "--draft-vocab", vocab]
        for k, v in args.items():
            cmd += [k] if v is None else [k, v]
        self.p = self.spawn("first", cmd, env, spec.get("cpus", ""), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        threading.Thread(target=self.read, daemon=True).start()
        while self.take(420)[1][0] != "READY":
            pass
        self.load_s = time.monotonic() - self.t_start

    def spawn(self, name, cmd, env, cpus, **kw):
        path = OUT / f"{self.label}.{name}.log"
        self.logs[name] = path
        cores = cpu_set(cpus)
        if self.spec.get("prof"):
            cmd = [os.environ["SIX_NSYS"] + "/bin/nsys", "profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none", "--cpuctxsw=none",
                   "--cuda-flush-interval=500", f"--output={OUT}/{self.label}.{name}"] + cmd
        p = subprocess.Popen(cmd, cwd=TREE, env=env, stderr=path.open("wb"), preexec_fn=(lambda: os.sched_setaffinity(0, cores)) if cores else None,
                             **{"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, **kw})
        self.procs.append((name, p))
        return p

    def read(self):
        for line in self.p.stdout:
            if words := line.decode(errors="replace").split():   # nsys has blank lines of its own
                self.lines.put((time.monotonic(), words))
        self.lines.put((time.monotonic(), ["EOF"]))

    def take(self, timeout=300):
        end = time.monotonic() + timeout
        while True:
            try:
                at, w = self.lines.get(timeout=2)
                break
            except queue.Empty:
                for name, p in self.procs:
                    if p.poll() is not None:
                        raise RuntimeError(f"{self.label}: the {name} process ended ({p.returncode}): {self.tail(name)}") from None
                if time.monotonic() > end:
                    raise RuntimeError(f"{self.label}: STALL, nothing from the engine in {timeout} s: {self.tail('first')}") from None
        if w[0] == "EOF" or w[0] == "ERR":
            time.sleep(0.5)
            raise RuntimeError(f"{self.label}: {' '.join(w)}: {self.tail('first')}")
        return at, w

    def tail(self, name):
        return " | ".join(self.logs[name].read_text(errors="replace").splitlines()[-3:])

    def send(self, line):
        self.p.stdin.write((line + "\n").encode())
        self.p.stdin.flush()

    @staticmethod
    def keys(kw):
        return " ".join(f"{k}={v}" for k, v in {"temperature": 0, "seed": 42, "ckpt": 0, **kw}.items())

    @staticmethod
    def done(w):   # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <accepted> <offered> <reused>
        return dict(generated=int(w[1]), prompt=int(w[2]), prompt_ms=float(w[3]), decode_ms=float(w[4]), finish=w[5], accepted=int(w[6]),
                    offered=int(w[7]), reused=int(w[8]))

    def solo(self, ids, max_new, timeout=300, stop_after=None, pictures=None, **kw):
        t0 = time.monotonic()   # pictures: a file of the encoder's rows, for the prompt's image tokens
        self.send(f"GENI {max_new} {self.keys(kw)} {pictures} {','.join(map(str, ids))}" if pictures else f"GEN {max_new} {self.keys(kw)} {','.join(map(str, ids))}")
        tokens, times, first = [], [], None
        while True:
            at, w = self.take(timeout)
            if w[0] == "T":
                first = first or at
                tokens.append(int(w[1]))
                times.append(at)
                if stop_after and len(tokens) == stop_after:
                    self.send("STOP")
            elif w[0] == "PP" and stop_after == 0:
                self.send("STOP")
                stop_after = None
            elif w[0] == "DONE":
                return dict(self.done(w), ttft_ms=1e3 * (first - t0) if first else None, wall_ms=1e3 * (at - t0), tokens=tokens, times=times, sent=t0, ended=at)

    def batch(self, reqs, timeout=300, at_token=None, begun=None, while_=None):
        """Every request at once, each in a slot. at_token {n: i}: request n is sent when request i's first token comes. begun:
        an event, set once all of them write; while_: the others are stopped when this one of them has ended."""
        t0 = time.monotonic()
        held = dict(at_token or {})
        rows = [dict(tokens=[], times=[], sent=None) for _ in reqs]

        def go(n):
            ids, max_new, kw = reqs[n]
            rows[n]["sent"] = time.monotonic()
            self.send(f"BGEN {n} {max_new} {self.keys(kw)} {','.join(map(str, ids))}")

        for n in range(len(reqs)):
            if n not in held:
                go(n)
        order, left, reading = [], len(reqs), None
        last_admit = first_done = None
        while left:
            at, w = self.take(timeout)
            if w[0] == "T":
                reading = at, int(w[1])
            elif w[0] == "DONE":
                order.append((reading, self.done(w)))
            elif w[0] == "BADM":
                n = int(w[1])
                (first, tok), d = order.pop()
                rows[n].update(d, admitted=at, ttft_ms=1e3 * (first - rows[n]["sent"]))
                rows[n]["tokens"].append(tok)
                rows[n]["times"].append(first)
                last_admit = at
                if w[2] == "0":
                    rows[n]["ended"] = at
                    first_done = first_done or at
                    left -= 1
                for k in [k for k, v in held.items() if v == n]:
                    del held[k]
                    go(k)
                if begun and all(r["tokens"] for r in rows):
                    begun.set()
            elif w[0] == "BT":
                rows[int(w[1])]["tokens"].append(int(w[2]))
                rows[int(w[1])]["times"].append(at)
            elif w[0] == "BDONE":   # BDONE <slot> <produced> <finish> <ms> <accepted> <offered> <rounds>
                r = rows[int(w[1])]
                r.update(ended=at, produced=int(w[2]), finish=w[3], batch_ms=float(w[4]), accepted=int(w[5]), offered=int(w[6]), rounds=int(w[7]))
                first_done = first_done or at
                left -= 1
            if while_ is not None and "ended" in rows[while_]:
                for n in [n for n, r in enumerate(rows) if "ended" not in r]:
                    self.send(f"BSTOP {n}")
                while_ = None
        end = max(r["ended"] for r in rows)
        total = sum(len(r["tokens"]) for r in rows)
        inside = sum(last_admit < t <= first_done for r in rows for t in r["times"]) if first_done > last_admit else 0
        return dict(wall_ms=1e3 * (end - t0), tokens_total=total, overall_tps=total / (end - t0),
                    every_tps=inside / (first_done - last_admit) if inside else None, every_ms=1e3 * (first_done - last_admit), rows=rows)

    def tool(self):
        said = None
        while said is None:
            try:
                said, _ = self.p.communicate(timeout=2)   # again after a timeout: nothing it said is lost
            except subprocess.TimeoutExpired:
                for name, p in self.procs:   # one that fails before it opens the pair's file is waited for by the other for half an hour
                    if p.poll() not in (None, self.spec.get("ends", {}).get(name, 0)):
                        raise RuntimeError(f"{self.label}: the {name} process ended ({p.returncode}): {self.tail(name)}") from None
                if time.monotonic() - self.t_start > 1200:
                    raise RuntimeError(f"{self.label}: not through in 1200 s: {self.tail('first')}") from None
        (OUT / f"{self.label}.out").write_bytes(said)
        self.quit_s = 0.0
        yield "tool", dict(took_s=time.monotonic() - self.t_start, exit=self.p.returncode, said=said.decode(errors="replace").strip()[-600:])

    def close(self):
        try:
            if self.p.poll() is None:
                if self.spec.get("prof"):
                    time.sleep(1.2)   # the trace's last buffers are saved within half a second, and lost at the exit
                t = time.monotonic()
                self.send("QUIT")
                self.p.wait(180 if self.spec.get("prof") else 60)
                self.quit_s = time.monotonic() - t
            for name, p in self.procs:
                p.wait(180 if self.spec.get("prof") else 60)   # nsys writes its report last
            codes = {name: p.returncode for name, p in self.procs}
        finally:
            for _, p in self.procs:
                if p.poll() is None:
                    p.kill()
                    p.wait()
            if os.path.exists(PIPE):
                os.unlink(PIPE)
        return codes


# ---- the tests: each yields (name, metrics, token lists)
def solo_row(r):
    """tps: from the first token on. The engine's decode_ms starts at the end of the first stage's read, and with two
    stages the first window then waits for the last one's pass (0.6 s after 100k tokens): that is in ttft_ms."""
    n, first = r["generated"], r["ttft_ms"] - r["prompt_ms"]
    return dict(prompt=r["prompt"], prompt_ms=r["prompt_ms"], generated=n, decode_ms=r["decode_ms"],
                tps=1e3 * (n - 1) / (r["decode_ms"] - first) if n > 1 and r["decode_ms"] > first else None,
                ttft_ms=r["ttft_ms"], accepted=r["accepted"], offered=r["offered"], finish=r["finish"])


def t_solo(e):
    """One request at a time: a code edit and new code, greedy, twice each; new code and prose with prod's sampling, three
    seeds each (how fast a reply comes hangs on what it says, so one seed compares two texts)."""
    for name, n, kws in (("edit1", 640, [{}] * 2), ("code1", 640, [{}] * 2), ("code1s", 512, [dict(PROD_SAMPLING, seed=x) for x in (7, 8, 9)]),
                         ("prose2", 512, [dict(PROD_SAMPLING, seed=x) for x in (11, 12, 13)])):
        for kw in kws:
            r = e.solo(prompt(name.rstrip("s") if name == "code1s" else name), n, **kw)
            yield f"solo/{name}", solo_row(r), [r["tokens"]]


def t_sampled(e):
    """Sampled replies with fixed seeds, for telling two layouts' random draws apart."""
    for name, seed in (("code1", 7), ("code1", 8), ("prose2", 11)):
        r = e.solo(prompt(name), 512, **dict(PROD_SAMPLING, seed=seed))
        yield f"sampled/{name}-{seed}", solo_row(r), [r["tokens"]]


def t_short(e):
    """Short prompts, cold, one token each: the read's own time and what a client waits."""
    for n in (17, 49, 128, 512, 1024, 2048, 4096):
        for k in range(2):
            r = e.solo(cut(n, 1000 + 7000 * k + 37 * n % 5000), 1)
            yield f"short/{n}", dict(prompt=n, prompt_ms=r["prompt_ms"], ttft_ms=r["ttft_ms"], reused=r["reused"]), [r["tokens"]]


def t_turn(e):
    """A conversation's next turns over a 20k context, its cache on as a client's is: what an agent waits at each."""
    ids = cut(20000, 500, "long114")
    r = e.solo(ids, 40, ckpt=1)
    text = prompt("long164")
    for k, n in enumerate((30, 300, 1500) * 2):
        said = r["tokens"] if r["tokens"][-1] == TAIL[0] else r["tokens"] + TAIL[:1]
        ids = ids + said + TAIL[1:2] + USER + text[30000 + 2000 * k:][:n] + TAIL
        r = e.solo(ids, 40, ckpt=1)
        yield f"turn/{n}", dict(ttft_ms=r["ttft_ms"], prompt_ms=r["prompt_ms"], read=r["prompt"] - r["reused"], reused=r["reused"]), [r["tokens"]]


def t_reads(e, sizes=(16, 48, 100, 200, 400, 800) * 3):
    """The same by how much a turn adds, 16 to 800 tokens (a coding agent's median is about 200): what each waits for its first
    token, and the read's part of it."""
    ids = cut(20000, 500, "long114")
    r = e.solo(ids, 40, ckpt=1)
    text = prompt("long164")
    for k, n in enumerate(sizes):
        said = r["tokens"] if r["tokens"][-1] == TAIL[0] else r["tokens"] + TAIL[:1]
        ids = ids + said + TAIL[1:2] + USER + text[20000 + 1000 * k:][:n] + TAIL
        r = e.solo(ids, 16, ckpt=1)
        yield f"reads/{n}", dict(ttft_ms=r["ttft_ms"], prompt_ms=r["prompt_ms"], read=r["prompt"] - r["reused"]), [r["tokens"]]


def t_longer(e):
    """And 1,000 to 14,000 tokens: a file read, a long log."""
    yield from t_reads(e, (1000, 1400, 2000, 2800, 4000) * 3 + (8000, 14000) * 2)


def t_swap(e):
    """Three conversations started together, each on its own lane, then taking turns one request at a time, 200 tokens each."""
    ids = [cut(6000, 1000 + 9000 * k) for k in range(3)]
    said = [r["tokens"] for r in e.batch([(x, 40, dict(ckpt=1)) for x in ids])["rows"]]
    for turn in range(9):
        k = turn % 3
        ids[k] = ids[k] + said[k] + (TAIL[:1] if said[k][-1] != TAIL[0] else []) + TAIL[1:2] + USER + prompt("long114")[20000 + 700 * turn:][:120] + TAIL
        r = e.solo(ids[k], 200, ckpt=1)
        said[k] = r["tokens"]
        yield "swap/turn", dict(tps=1e3 * r["generated"] / r["decode_ms"], ttft_ms=r["ttft_ms"], decode_ms=r["decode_ms"], generated=r["generated"],
                                reused=r["reused"]), [r["tokens"]]


def t_switch(e):
    """Two conversations of 40k tokens on one lane, turn about: each turn parks the other and brings this one back."""
    ids = [cut(40000, 100 + 60000 * k) for k in range(2)]
    for turn in range(6):
        k = turn % 2
        r = e.solo(ids[k], 40, ckpt=1)
        if turn >= 2:
            yield "switch/40k", dict(ttft_ms=r["ttft_ms"], prompt_ms=r["prompt_ms"], reused=r["reused"], read=r["prompt"] - r["reused"]), [r["tokens"]]
        said = r["tokens"] if r["tokens"][-1] == TAIL[0] else r["tokens"] + TAIL[:1]
        ids[k] = ids[k] + said + TAIL[1:2] + USER + prompt("long114")[20000 + 700 * turn:][:60] + TAIL


def batch_row(b):
    return dict(every_tps=b["every_tps"], every_ms=b["every_ms"], overall_tps=b["overall_tps"], wall_ms=b["wall_ms"], tokens=b["tokens_total"],
                accepted=sum(r["accepted"] for r in b["rows"]), offered=sum(r["offered"] for r in b["rows"]), rounds=[r.get("rounds") for r in b["rows"]],
                ttft_ms=[round(r["ttft_ms"], 1) for r in b["rows"]], prompt_ms=[r["prompt_ms"] for r in b["rows"]])


def t_lanes(e):
    """2, 4 and 6 lanes: all on the lab's code prompt (its 12-20 figures), then six different requests."""
    for n in (2, 4, 6):
        b = e.batch([(prompt("code1"), 256, {})] * n)
        yield f"lanes/code1x{n}", batch_row(b), [r["tokens"] for r in b["rows"]]
    yield from t_mixed6(e)


def t_lanes3(e):
    """t_lanes three times over: one run of several streams is a few percent off the next, as the plans of their windows differ."""
    for _ in range(3):
        yield from t_lanes(e)


def t_mixed6(e):
    """Six different requests at once: two edits, two new code, two prose, greedy and sampled."""
    reqs = [(prompt("edit1"), 384, {}), (prompt("code1"), 384, {}), (prompt("prose2"), 384, dict(PROD_SAMPLING, seed=11)),
            (prompt("open1"), 384, dict(PROD_SAMPLING, seed=5)), (prompt("code1"), 384, dict(PROD_SAMPLING, seed=7)), (prompt("prose1"), 384, {})]
    b = e.batch(reqs)
    yield "lanes/mixed6", batch_row(b), [r["tokens"] for r in b["rows"]]


LONG = 73060


def t_long1(e):
    """One cold 73k prompt."""
    r = e.solo(cut(LONG, 100), 24, timeout=120)
    yield "long/1", dict(prompt=r["prompt"], prompt_ms=r["prompt_ms"], read_tps=1e3 * (r["prompt"] - r["reused"]) / r["prompt_ms"], ttft_ms=r["ttft_ms"],
                         decode_ms=r["decode_ms"], generated=r["generated"]), [r["tokens"]]


def t_long6(e):
    """Six cold 73k prompts at once, a short answer each: the wave that stalled."""
    b = e.batch([(cut(LONG, 200 + 15000 * k), 24, {}) for k in range(6)], timeout=150)
    yield "long/6", dict(batch_row(b), read_tps=1e3 * 6 * LONG / b["wall_ms"]), [r["tokens"] for r in b["rows"]]


def deep(n, at=40):
    """cut() for up to 278k tokens: long164's text, then long114's."""
    body = prompt("long164")[3:-9] + prompt("long114")[3:-9]
    return USER + body[at:at + n - len(USER) - len(TAIL)] + TAIL


def t_prof(e):
    """A little of each kind of work for a trace (prof), a pause before each; from, to: its wall-clock seconds."""
    e.solo(prompt("code1"), 32)
    for name, f in (("code1", lambda: e.solo(prompt("code1"), 160)), ("edit1", lambda: e.solo(prompt("edit1"), 200)),
                    ("code1x6", lambda: e.batch([(prompt("code1"), 96, {})] * 6)), ("read128", lambda: e.solo(cut(128, 3000), 1)),
                    ("read8k", lambda: e.solo(cut(8192, 5000), 1))):
        time.sleep(0.3)
        t0 = time.time()
        r = f()
        n = r.get("tokens_total") or r["generated"]
        yield f"prof/{name}", {"from": t0, "to": time.time(), "wall_ms": r["wall_ms"], "generated": n}, []


def next_turns(e, ids, max_new, seed):
    """The conversations read, a few tokens each, then a short next turn of every one at once: all of them decode together
    whatever share the lanes got while the others were read."""
    read = e.batch([(x, 8, dict(ckpt=1)) for x in ids], timeout=150)
    asks = []
    for k, (x, r) in enumerate(zip(ids, read["rows"])):
        said = r["tokens"] if r["tokens"][-1] == TAIL[0] else r["tokens"] + TAIL[:1]
        asks.append((x + said + TAIL[1:2] + USER + prompt("long114")[20000 + 700 * k:][:40] + TAIL, max_new, dict(PROD_SAMPLING, seed=seed + k, ckpt=1)))
    b = e.batch(asks, timeout=150)
    return dict(batch_row(b), read_ms=read["wall_ms"], reused=[r["reused"] for r in b["rows"]]), [r["tokens"] for r in b["rows"]]


def t_depth(e):
    """A lone stream deep in its conversation: 100k tokens read once, then the reply three times, a seed each."""
    ids = cut(100000, 40)
    r = e.solo(ids, 1, ckpt=1)
    yield "depth/read", dict(ttft_ms=r["ttft_ms"], prompt_ms=r["prompt_ms"], prompt=r["prompt"]), []
    for seed in (9, 10, 11):
        r = e.solo(ids, 400, **dict(PROD_SAMPLING, seed=seed, ckpt=1))
        yield "deep/1x100k", solo_row(r), [r["tokens"]]


def t_prof_depth(e):
    """t_prof's trace at 100k and at 200k tokens: one reply of a lone stream each."""
    for n in (100000, 200000):
        ids = deep(n)
        e.solo(ids, 1, ckpt=1)
        time.sleep(0.3)
        t0 = time.time()
        r = e.solo(ids, 128, **dict(PROD_SAMPLING, seed=10, ckpt=1))
        yield f"prof/{n // 1000}k", {"from": t0, "to": time.time(), "wall_ms": r["wall_ms"], "generated": r["generated"]}, []


def t_deep133(e):
    """A lone stream 133k tokens into its conversation, about where agents' sessions are: a dozen seeds."""
    ids = deep(133000)
    r = e.solo(ids, 1, ckpt=1)
    yield "depth/read", dict(ttft_ms=r["ttft_ms"], prompt_ms=r["prompt_ms"], prompt=r["prompt"]), []
    for seed in range(60, 72):
        r = e.solo(ids, 400, **dict(PROD_SAMPLING, seed=seed, ckpt=1))
        yield "deep/1x133k", solo_row(r), [r["tokens"]]


def t_wide(e):
    """As many streams as the engine has lanes (--batch), three times: new code, then a mix; and what the lanes cost one
    stream and two. pause: a lane's longest wait for a token while no prompt is read."""
    n = int({**BASE_ARGS, **e.spec.get("args", {})}["--batch"])
    code = lambda k: [(prompt("code1"), 256, dict(PROD_SAMPLING, seed=100 + 20 * k + i)) for i in range(n)]
    kinds = (("edit1", 384), ("code1", 384), ("prose2", 384), ("prose1", 256), ("code1", 256), ("prose2", 256))
    mix = lambda k: [(prompt(kinds[i % 6][0]), kinds[i % 6][1], dict(PROD_SAMPLING, seed=300 + 20 * k + i)) for i in range(n)]
    for name, asks in (("code", code), ("mix", mix)):
        for k in range(3):
            b = e.batch(asks(k), timeout=150)
            all_in = max(r["times"][0] for r in b["rows"])
            pause = max((y - x for r in b["rows"] for x, y in zip(r["times"], r["times"][1:]) if x > all_in), default=0.0)
            row = batch_row(b)
            yield f"wide/{name}", dict(n=n, every_tps=row["every_tps"], a_stream=(row["every_tps"] or 0) / n, overall_tps=row["overall_tps"], pause_ms=1e3 * pause,
                                       last_first_ms=max(r["ttft_ms"] for r in b["rows"]), accepted=row["accepted"], offered=row["offered"]), [r["tokens"] for r in b["rows"]]
    for k in range(3):
        r = e.solo(prompt("code1"), 384, **dict(PROD_SAMPLING, seed=21 + k))
        yield "wide/one", solo_row(r), [r["tokens"]]
    for k in range(3):
        b = e.batch(code(k)[:2], timeout=150)
        yield "wide/two", batch_row(b), [r["tokens"] for r in b["rows"]]


def t_seeds(e):
    """Sampled replies alone, a dozen seeds a prompt: how many drafts stand differs from text to text."""
    for name, seed in (("code1", 21), ("prose2", 41)):
        for k in range(12):
            r = e.solo(prompt(name), 384, **dict(PROD_SAMPLING, seed=seed + k))
            yield f"seeds/{name}", solo_row(r), [r["tokens"]]


def t_deep(e):
    """Long conversations decoding: one of 100k tokens alone (t_depth), then three of 50k together."""
    yield from t_depth(e)
    row, said = next_turns(e, [cut(50000, 300 + 55000 * k) for k in range(3)], 400, 20)
    yield "deep/3x50k", row, said


def t_full(e):
    """Six conversations of 200k tokens, decoding together: more K/V than either stage has before it lends."""
    row, said = next_turns(e, [deep(200000, 13000 * k) for k in range(6)], 300, 30)
    lent = [x.split("fnx: arena: ")[1] for name in e.logs for x in e.logs[name].read_text(errors="replace").splitlines() if "slots lent" in x]
    yield "deep/6x200k", dict(row, read_tps=1e3 * 6 * 200000 / row["read_ms"], lends=len(lent), last_lend=lent[-1][:160] if lent else ""), said


def t_beside(e):
    """A cold 73k prompt read while another lane decodes: what each costs the other."""
    b = e.batch([(prompt("code1"), 1200, dict(PROD_SAMPLING, seed=3)), (cut(LONG, 9000), 24, {})], timeout=150, at_token={1: 0})
    a, r = b["rows"]
    during = [t for t in a["times"] if r["sent"] < t < r["times"][0]]
    gaps = [y - x for x, y in zip(during, during[1:])]
    yield "long/beside", dict(prompt_ms=r["prompt_ms"], read_tps=1e3 * LONG / r["prompt_ms"], ttft_ms=r["ttft_ms"],
                              lane_tokens_during=len(during), lane_tps_during=len(during) / (r["times"][0] - r["sent"]),
                              lane_gap_max_ms=1e3 * max(gaps, default=0), wall_ms=b["wall_ms"]), [x["tokens"] for x in b["rows"]]


class Engines:
    """A layout's engines, loaded at the same time, and closed so."""
    def __init__(self, label, spec):
        self.engines, self.procs, self.logs, bad = [], [], {}, []

        def load(k, own):
            e = Engine.__new__(Engine)
            e.procs = []
            self.engines.append(e)
            try:
                e.__init__(f"{label}.{k}", {**spec, **own})
            except Exception as x:
                bad.append(x)
        t0 = time.monotonic()
        each(load, *zip(*enumerate(spec["engines"])))
        self.engines.sort(key=lambda e: e.label)
        for e in self.engines:
            self.procs += e.procs
            self.logs |= {f"{e.label}.{k}": v for k, v in e.logs.items()}
        if bad:
            raise bad[0]
        self.logs["first"], self.load_s = self.engines[0].logs["first"], time.monotonic() - t0

    def close(self):
        codes = {}
        for e in self.engines:
            codes |= {f"{e.label}.{k}": v for k, v in e.close().items()}
        self.quit_s = max(e.quit_s for e in self.engines)
        return codes


def each(f, *columns):
    """f of each row, on a thread a row, all let go at the same moment; the first of their errors is raised."""
    rows, out, errors = list(zip(*columns)), {}, []
    start = threading.Barrier(len(rows))

    def run(k):
        try:
            start.wait(30)
            out[k] = f(*rows[k])
        except Exception as x:
            errors.append(x)
    threads = [threading.Thread(target=run, args=(k,), daemon=True) for k in range(len(rows))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return [out[k] for k in range(len(rows))]


def halves(e):
    return getattr(e, "engines", [e])


def at_once(e, asks, timeout=300):
    """The requests at the same moment, shared out evenly between the layout's engines: one that gets a single request answers it
    alone, as its front end would have it (GEN: windows ahead, all its drafts), one with several in its slots. every_tps: the
    tokens a second of all of them together from the last one's first token to the first one's end."""
    def some(engine, mine):
        if len(mine) == 1:
            ids, n, kw = mine[0]
            return [engine.solo(ids, n, timeout, **kw)]
        return engine.batch(mine, timeout)["rows"]
    group = halves(e)
    parts = [(g, asks[k::len(group)]) for k, g in enumerate(group) if asks[k::len(group)]]
    rows = [r for part in each(some, *zip(*parts)) for r in part]
    begun, over = max(r["times"][0] for r in rows), min(r["ended"] for r in rows)
    inside = sum(begun < t <= over for r in rows for t in r["times"])
    wall = max(r["ended"] for r in rows) - min(r["sent"] for r in rows)
    back = [None] * len(asks)   # in the order they were asked
    for k, (g, mine) in enumerate(parts):
        for i in range(len(mine)):
            back[i * len(group) + k] = rows[sum(len(m) for _, m in parts[:k]) + i]
    return dict(n=len(asks), every_tps=inside / (over - begun) if over > begun and inside else None, every_ms=1e3 * (over - begun),
                overall_tps=sum(len(r["tokens"]) for r in rows) / wall, wall_ms=1e3 * wall, ttft_ms=[round(r["ttft_ms"], 1) for r in back],
                reused=[r["reused"] for r in back], accepted=sum(r["accepted"] for r in rows), offered=sum(r["offered"] for r in rows)), back


def beside(e, ask, writers, timeout=300):
    """`ask` while the writers write, on the other one of two engines or in the slots of the same: sent when all of them have
    begun, and they are stopped when it has its answer. Its row, theirs."""
    group = halves(e)
    if len(group) == 1:
        rows = e.batch([ask, *writers], timeout, at_token={0: len(writers)}, while_=0)["rows"]
        return rows[0], rows[1:]
    begun, got, (ids, n, kw) = threading.Event(), {}, ask

    def write():
        got.update(group[1].batch(writers, timeout, begun=begun))
        begun.set()

    def read():
        if not begun.wait(60) or got:
            raise RuntimeError("the writers did not write")
        r = group[0].solo(ids, n, timeout, **kw)
        for k in range(len(writers)):
            group[1].send(f"BSTOP {k}")
        return r
    r = each(lambda f: f(), (read, write))[0]
    return r, got["rows"]


def rate(rows, lo, hi):
    return sum(lo < t < hi for r in rows for t in r["times"]) / (hi - lo)


def turned(ids, said, k, n):
    """The conversation with its reply, and a user's next turn of n tokens."""
    said = said if said[-1] == TAIL[0] else said + TAIL[:1]
    return ids + said + TAIL[1:2] + USER + prompt("long114")[20000 + 1700 * k:][:n] + TAIL


def t_both_code(e):
    """1 to 8 streams of new code at once, three times over."""
    for k in range(3):
        for n in (1, 2, 4, 6, 8):
            row, rows = at_once(e, [(prompt("code1"), 384, dict(PROD_SAMPLING, seed=100 * (k + 1) + i)) for i in range(n)])
            yield f"both/code x{n}", row, [r["tokens"] for r in rows]


def t_both_deep(e):
    """The same with 50k tokens of context each: eight conversations read, then 8, 6, 4, 2 and 1 of them write on, twice."""
    ids = [cut(50000, 300 + 15000 * k) for k in range(8)]
    row, rows = at_once(e, [(x, 8, dict(ckpt=1)) for x in ids])
    yield "both/read 8x50k", dict(row, read_tps=1e3 * 400000 / row["wall_ms"]), [r["tokens"] for r in rows]
    said, turn = [r["tokens"] for r in rows], 0
    for _ in range(2):
        for n in (8, 6, 4, 2, 1):
            for k in range(n):
                ids[k] = turned(ids[k], said[k], turn, 40)
                turn += 1
            row, rows = at_once(e, [(ids[k], 300, dict(PROD_SAMPLING, seed=turn + k, ckpt=1)) for k in range(n)])
            said[:n] = [r["tokens"] for r in rows]
            yield f"both/50k x{n}", row, said[:n]


def t_both_turn(e):
    """An agent's next turn on a 20k conversation, 300 and 1,500 new tokens: nobody else there, then beside two writers."""
    x = cut(20000, 500, "long114")
    said = halves(e)[0].batch([(x, 40, dict(ckpt=1))])["rows"][0]["tokens"]   # slot 0, where its next turns go
    for k in range(12):
        n = (300, 1500)[k % 2]
        x = turned(x, said, k, n)
        ask = (x, 40, dict(ckpt=1))
        if k < 6:
            r = halves(e)[0].solo(x, 40, ckpt=1)
        else:
            r, _ = beside(e, ask, [(prompt("code1"), 1500, dict(PROD_SAMPLING, seed=60 + 2 * k + i)) for i in range(2)])
        said = r["tokens"]
        yield f"both/turn {n}{' beside' if k > 5 else ''}", dict(ttft_ms=r["ttft_ms"], prompt_ms=r["prompt_ms"], read=r["prompt"] - r["reused"], reused=r["reused"]), [said]


def t_both_long(e):
    """A cold prompt of 73k tokens beside two writers, twice: when its first token comes, and what they write meanwhile."""
    for k in range(2):
        r, w = beside(e, (cut(LONG, 9000 + 30000 * k), 24, {}), [(prompt("code1"), 6000, dict(PROD_SAMPLING, seed=80 + 2 * k + i)) for i in range(2)])
        lo, hi = r["sent"], min([r["times"][0], *(v["ended"] for v in w)])   # (one that came to its own end counts until there)
        gaps = [y - x for v in w for x, y in zip(v["times"], v["times"][1:]) if lo < y and x < hi]
        yield "both/73k beside", dict(ttft_ms=r["ttft_ms"], read_tps=1e3 * LONG / r["ttft_ms"], writers_tps=rate(w, lo, hi), writers_ms=1e3 * (hi - lo),
                                      writers_gap_max_ms=1e3 * max(gaps, default=0)), [r["tokens"]]


def t_both_room(e):
    """By the engines' own words at their start: the K/V positions there are before an expert gives way, how many conversations of
    133k tokens that is, and the experts already in RAM."""
    own, fit, ram = [], 0, []
    for g in halves(e):
        said = "\n".join(p.read_text(errors="replace") for p in g.logs.values())
        pages = [int(x) for x in re.findall(r"the K/V pool's own (\d+) pages", said) + re.findall(r"(\d+) context pages before it lends", said)]
        size = [int(b) // int(a) for a, b in re.findall(r"(\d+) (?:context )?pages \((\d+) positions\)", said)]
        own.append(min(pages) * max(size) if pages and size else 0)
        fit += own[-1] // 133000
        ram.append(max([int(x) for x in re.findall(r"(\d+) of \d+ routed experts", said)], default=0))
    yield "both/room", dict(positions=own, conversations_133k=fit, experts_in_ram_most_on_a_card=ram), []


def t_clone(e):
    """While a lane decodes behind a long prompt: the same prompt again, which its conversation can be copied for, then one
    that parts from it near the end of a long message, so that its last usable checkpoint is the system text's end."""
    body = prompt("long164")[3:-9]
    system = [248045, 8678, 198] + body[90000:91500] + [248046, 198]
    a = system + USER + body[:30000] + TAIL
    parts = system + USER + body[:29800] + body[95000:95200] + TAIL
    b = e.batch([(a, 900, dict(ckpt=1)), (a, 100, dict(ckpt=1)), (parts, 24, dict(ckpt=1))], timeout=150, at_token={1: 0, 2: 1})
    lane, same, other = b["rows"]
    copies = [x.split("sfnx: ")[1] for x in e.logs["first"].read_text(errors="replace").splitlines() if " cloned " in x]

    def gap(r):   # the longest the decoding lane stood still while r was admitted
        t = [x for x in lane["times"] if x <= r["sent"]][-1:] + [x for x in lane["times"] if r["sent"] < x < r["times"][0]] + [r["times"][0]]
        return 1e3 * max(y - x for x, y in zip(t, t[1:]))

    yield "clone", dict(prompt=len(a), first_ms=lane["ttft_ms"], same_ttft_ms=same["ttft_ms"], same_reused=same["reused"], same_gap_ms=gap(same),
                        same_answer=same["tokens"] == lane["tokens"][:len(same["tokens"])], parts_ttft_ms=other["ttft_ms"], parts_reused=other["reused"],
                        parts_gap_ms=gap(other), copies=copies), [r["tokens"] for r in b["rows"]]


def t_cancel(e):
    """A stop during decode, a stop during a long read, then the same question as before: the same answer."""
    want = e.solo(prompt("code1"), 48)["tokens"]
    a = e.solo(prompt("code1"), 2000, stop_after=20)
    b = e.solo(cut(LONG, 3000), 24, stop_after=0)
    again = e.solo(prompt("code1"), 48)["tokens"]
    if a["finish"] != "cancel" or b["finish"] != "cancel" or again != want:
        raise RuntimeError(f"cancel: finishes {a['finish']} / {b['finish']}, the answer after {'the same' if again == want else 'CHANGED'}")
    yield "cancel", dict(decode_wall_ms=a["wall_ms"], read_wall_ms=b["wall_ms"], read_stopped_at=b["prompt"]), [again]


def t_picture(e):
    """The repo's picture (ref/img/sphinx, its encoder rows with it) described, greedy, twice; then a prompt without one."""
    said = [e.solo(prompt("img/sphinx"), 160, pictures=TREE / "ref/img/sphinx.sve")["tokens"] for _ in range(2)]
    r = e.solo(prompt("img/sphinx"), 160, pictures=TREE / "ref/img/sphinx.sve", ckpt=1)
    after = e.solo(prompt("code1"), 48)
    if said[0] != said[1] or r["tokens"] != said[0]:
        raise RuntimeError("picture: another answer the second time")
    yield "picture", dict(solo_row(r), after=after["generated"]), [r["tokens"]]


def t_soak(e, seconds=240):
    """Traffic: 1 to 6 requests at a time, 60 to 40,000 tokens long, greedy and sampled, one in four stopped part way; alone,
    as solo requests. Then the same question as before: the same answer. No word from the engine for 60 s: a stall."""
    rng = random.Random(5)
    want = e.solo(prompt("code1"), 200)["tokens"]
    levels = [rng.choice((1, 1, 2, 2, 3, 4, 6)) for _ in range(1 + seconds // 15)]
    busy, order, tokens, solos, sent, stopped, gap, reading = {}, [], 0, 0, 0, 0, 0.0, 0.0
    t0 = time.monotonic()

    def ask():
        n = rng.choice((60, 60, 700, 2500, 2500, 9000, 40000))
        return cut(n, rng.randrange(100000)), rng.randrange(40, 400), dict(PROD_SAMPLING, seed=rng.randrange(1 << 30)) if rng.random() < 0.6 else {}

    while (t := time.monotonic() - t0) < seconds or busy:
        level = levels[int(t // 15)] if t < seconds else 0
        if level == 1 and not busy:
            ids, n, kw = ask()
            tokens += len(e.solo(ids, n, stop_after=rng.randrange(1, 30) if rng.random() < 0.25 else None, **kw)["tokens"])
            solos += 1
            continue
        while len(busy) < level:
            slot = min(set(range(6)) - set(busy))
            ids, n, kw = ask()
            busy[slot] = dict(last=None, stop=rng.randrange(1, n) if rng.random() < 0.25 else None, n=0)
            order.append(slot)
            sent += 1
            e.send(f"BGEN {slot} {n} {e.keys(kw)} {','.join(map(str, ids))}")
        at, w = e.take(60)
        if w[0] in ("PP", "T", "DONE"):
            reading = at
        elif w[0] == "BADM":
            order.remove(int(w[1]))
            if w[2] == "0":
                del busy[int(w[1])]
        elif w[0] == "BT":
            b = busy[int(w[1])]
            if b["last"] and reading < b["last"]:   # nobody read a prompt meanwhile
                gap = max(gap, at - b["last"])
            b["last"], b["n"], tokens = at, b["n"] + 1, tokens + 1
            if b["n"] == b["stop"]:
                e.send(f"BSTOP {w[1]}")
                stopped += 1
        elif w[0] == "BDONE":
            del busy[int(w[1])]
    again = e.solo(prompt("code1"), 200)["tokens"]
    if again != want or order:
        raise RuntimeError(f"soak: the answer after it {'the same' if again == want else 'CHANGED'}, never admitted: {order}")
    yield "soak", dict(seconds=time.monotonic() - t0, batched=sent, solo=solos, stopped=stopped, tokens=tokens, lane_gap_max_ms=1e3 * gap), [again]


def t_panel(e):
    """The 12-22 coding check's five questions with an exact answer: thinking off as it asked them (64 tokens), then on."""
    sys.path[:0] = [str(TREE), str(TREE / "front/vendor"), str(TREE / "front")]
    from front.frontend import ChatTemplate
    from front.server import load_tokenizer
    tok, chat = load_tokenizer(TREE / "data/tokenizer"), ChatTemplate(TREE / "data/tokenizer/chat_template.jinja")
    for mode, think, limit, kw in (("off", False, 64, {}), ("on", True, 6000, {}), ("on-sampled", True, 6000, dict(PROD_SAMPLING, seed=42))):
        right = {}
        for q in json.loads((HERE / "panel.json").read_text()):
            text = chat.render([dict(role="user", content=q["prompt"])], enable_thinking=think)
            r = e.solo(tok.encode(text, parse_special=True), limit, **kw)
            said = tok.decode([t for t in r["tokens"] if t not in (248044, 248046)])
            said = (said.decode("utf-8", "replace") if isinstance(said, bytes) else said).rsplit("</think>", 1)[-1].strip().strip("`").strip()
            right[q["id"]] = said == q["answer"]
            yield f"panel/{mode}/{q['id']}", dict(right=right[q["id"]], said=said[:80], want=q["answer"], generated=r["generated"], finish=r["finish"]), [r["tokens"]]
        yield f"panel/{mode}", dict(score=sum(right.values()), of=len(right)), []


TESTS = {k[2:]: v for k, v in list(globals().items()) if k.startswith("t_") and callable(v)}


def watch_heartbeat():
    """run.sh writes /out/heartbeat every few seconds; without it nobody watches the cards' temperature: stop."""
    while True:
        time.sleep(3)
        try:
            age = time.time() - (OUT / "heartbeat").stat().st_mtime   # its words are gone for a moment as they are written anew
        except (OSError, ValueError):
            continue   # being written
        if age > 20:
            log(f"no heartbeat for {age:.0f} s: stopping")
            for p in list(Engine.live):
                p.kill()
            os._exit(70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--only")
    ap.add_argument("--tests")
    a = ap.parse_args()
    order, layouts = [], {}
    for one in a.plan.split(","):
        plan = json.loads((HERE / "plans" / f"{one}.json").read_text())
        if both := layouts.keys() & plan["layouts"].keys():
            sys.exit(f"two plans have a layout {', '.join(sorted(both))}")
        layouts |= {name: {"tests": plan.get("tests", []), **spec} for name, spec in plan["layouts"].items()}
        order += plan["order"]
    (OUT / "plan.json").write_text(json.dumps(dict(order=order, layouts=layouts), indent=1))
    Engine.live = []
    spawn = Engine.spawn

    def tracked(self, *args, **kw):
        p = spawn(self, *args, **kw)
        Engine.live.append(p)
        return p

    Engine.spawn = tracked
    if (OUT / "heartbeat").exists():
        threading.Thread(target=watch_heartbeat, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(124))
    failed, count = 0, {}
    results = (OUT / "results.jsonl").open("a")
    tokens = (OUT / "tokens.jsonl").open("a")
    order = [x for x in order if not a.only or x.partition(":")[0] in a.only.split(",")]
    for entry in order:
        name, _, own = entry.partition(":")
        spec = served(layouts[name])
        count[name] = count.get(name, 0) + 1
        label = f"{name}.{count[name]}"
        e = None

        def put(test, metrics, toks=()):
            row = dict(layout=name, load=count[name], test=test, at=time.time(), **metrics)
            results.write(json.dumps(row) + "\n")
            results.flush()
            if toks:
                tokens.write(json.dumps(dict(layout=name, load=count[name], test=test, tokens=list(toks))) + "\n")
                tokens.flush()

        try:
            log(f"== {label}: loading")
            Engine.live.clear()
            if spec.get("front"):
                import service   # not named front: that is the tree's package (t_panel)
                for step, metrics in service.check(label, front_config(label, spec), TREE, OUT, Engine.live):
                    put(f"front/{step}", metrics)
                    log(f"{label} front/{step}: " + " ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()))
                continue
            if spec.get("replay"):
                import replay
                for step, metrics, turns in replay.run(label, front_config(label, spec), TREE, OUT, Engine.live, spec["replay"], TREE / spec.get("front_at", ".")):
                    for turn in turns:
                        results.write(json.dumps(dict(layout=name, load=count[name], test="replayed", phase=step, **turn)) + "\n")
                    put(f"replay/{step}", metrics)
                    log(f"{label} replay/{step}: " + " ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()))
                continue
            if "engines" in spec:
                e = Engines(label, spec)
            else:
                e = Engine.__new__(Engine)
                e.procs = []
                e.__init__(label, spec)
            if "tool" in spec:
                for test, metrics in e.tool():
                    put(test, metrics)
                    log(f"{label} {test}: " + " ".join(f"{k}={v}" for k, v in metrics.items()))
                codes = e.close()
                if codes != {n: spec.get("ends", {}).get(n, 0) for n in codes}:
                    raise RuntimeError(f"{label}: exit codes {codes}")
                continue
            ready = [x for x in e.logs["first"].read_text(errors="replace").splitlines() if "loaded in" in x]
            put("load", dict(load_s=e.load_s, line=ready[-1] if ready else ""))
            log(f"{label}: ready in {e.load_s:.0f} s; {ready[-1] if ready else ''}")
            for t in (a.tests or own).split(",") if a.tests or own else spec["tests"]:
                for test, metrics, toks in TESTS[t](e):
                    put(test, metrics, toks)
                    log(f"{label} {test}: " + " ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()))
            codes = e.close()
            put("close", dict(codes=codes, quit_s=e.quit_s))
            if any(codes.values()):
                raise RuntimeError(f"{label}: exit codes {codes}")
        except Exception as x:
            failed += 1
            log(f"{label}: FAILED: {x}")
            put("FAILED", dict(error=str(x)))
            for p in list(Engine.live):
                if p.poll() is None:
                    p.kill()
                    p.wait()
            if os.path.exists(PIPE):
                os.unlink(PIPE)
    summary(order)
    sys.exit(1 if failed else 0)


def summary(order):
    """The medians, a column a layout; then whether the greedy answers are the first layout's."""
    rows = [json.loads(x) for x in (OUT / "results.jsonl").read_text().splitlines()]
    names = list(dict.fromkeys(x.partition(":")[0] for x in order))
    show = (("solo/", "tps"), ("seeds/", "tps"), ("short/", "ttft_ms"), ("turn/", "ttft_ms"), ("reads/", "ttft_ms"), ("swap/", "tps"), ("swap/", "ttft_ms"), ("switch/", "ttft_ms"), ("panel/", "score"), ("lanes/", "every_tps"), ("lanes/", "overall_tps"), ("deep/", "tps"), ("deep/", "every_tps"), ("long/", "read_tps"), ("long/", "ttft_ms"),
            ("long/", "lane_tps_during"), ("both/", "every_tps"), ("both/turn", "ttft_ms"), ("both/73k", "ttft_ms"), ("both/73k", "writers_tps"),
            ("both/read", "wall_ms"), ("both/room", "conversations_133k"))
    print("\n%-28s" % "median (runs)" + "".join("%20s" % n for n in names))
    for test in dict.fromkeys(r["test"] for r in rows):
        for pre, key in show:
            if not test.startswith(pre):
                continue
            cells = []
            for n in names:
                v = [r[key] for r in rows if r["layout"] == n and r["test"] == test and isinstance(r.get(key), (int, float))]
                cells.append("%20s" % (f"{statistics.median(v):.1f} ({len(v)})" if v else "-"))
            if any(c.strip() != "-" for c in cells):
                print("%-28s" % f"{test} {key}" + "".join(cells))
    base, seen = {}, {}
    for x in (OUT / "tokens.jsonl").read_text().splitlines():
        r = json.loads(x)
        seen[r["layout"], r["load"], r["test"]] = nth = seen.get((r["layout"], r["load"], r["test"]), 0) + 1
        for i, t in enumerate(r["tokens"]):
            k = (r["test"], nth, i)
            if k not in base:
                base[k] = (r["layout"], t)
            elif base[k][1] != t and not r["test"].startswith(("short", "both/")):
                same = next((j for j, (p, q) in enumerate(zip(base[k][1], t)) if p != q), min(len(t), len(base[k][1])))
                print(f"tokens: {r['test']}[{i}] {r['layout']}.{r['load']} leaves {base[k][0]}'s at token {same} of {len(base[k][1])}")
    print(flush=True)


if __name__ == "__main__":
    main()
