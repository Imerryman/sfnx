"""Whether the coding answers of served runs are right: the five frozen tasks (serve_ab.py's groups serial, burst, scale1, scale3 and scale6), each
answer's code against its contract's checks, one container an answer, without a network. The extended ones also run the self_test they were asked for.

    grade_served.py QUALITY OUT.jsonl RUN/LABEL.jsonl...        on a CI VM (they are generated code)

QUALITY: a checkout's tools/ds41_quality (its checks and its container). Answers alike are graded once."""
import ast, collections, hashlib, json, re, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import grade
from cases import TASKS

if subprocess.run(["docker", "image", "inspect", grade.IMAGE], capture_output=True).returncode: grade.IMAGE = "python:3.12-slim"
FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def code_of(text):
    try: return grade.extract(text)
    except ValueError as e:
        blocks = FENCE.findall(text)
        if blocks: return max(blocks, key=len), f"largest of {len(blocks)} blocks ({e})"
        raise


def self_test(code):
    """-> how many asserts it has, and whether it runs through."""
    try: tree = ast.parse(code)
    except SyntaxError as e: return 0, f"syntax: {e}"
    f = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "self_test"), None)
    if f is None: return 0, "there is none"
    n = len({ast.dump(x) for x in ast.walk(f) if isinstance(x, ast.Assert)})
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "a.py").write_text(code + "\n\nself_test()\nprint('through')\n")
        (Path(d) / "a.py").chmod(0o444), Path(d).chmod(0o755)
        try:
            r = subprocess.run(["docker", "run", "--rm", "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
                                "--memory=160m", "--memory-swap=160m", "--cpus=1", "--pids-limit=16", "--tmpfs=/tmp:size=4m", f"--mount=type=bind,src={d},dst=/in,readonly",
                                "--entrypoint=python3", grade.IMAGE, "-I", "-B", "/in/a.py"], capture_output=True, timeout=40, text=True)
        except subprocess.TimeoutExpired: return n, "took too long"
    return n, "through" if r.returncode == 0 and "through" in r.stdout else (r.stderr.strip().splitlines() or ["?"])[-1][:200]


done, tally = {}, collections.OrderedDict()
with open(sys.argv[2], "w") as out:
    for name in sys.argv[3:]:
        for r in map(json.loads, open(name)):
            if r["group"] not in ("serial", "burst", "scale1", "scale3", "scale6"): continue
            task = next(k for k, t in TASKS.items() if t in r["request"])
            key = (Path(name).parent.name + "/" + Path(name).stem, r["group"])
            ext = r["request"].startswith("[extended]")
            row = dict(run=key[0], group=r["group"], label=r["label"], task=task, finish=r.get("finish"), n=r.get("n"))
            if "error" in r: row["verdict"] = "ERROR " + r["error"][:200]
            elif r["finish"] != "stop": row["verdict"] = "CUT OFF"
            else:
                h = hashlib.sha256((task + r["text"]).encode()).hexdigest()
                if h not in done:
                    try:
                        code, how = code_of(r["text"])
                        v = grade.evaluate(task, code.encode())
                        done[h] = dict(extraction=how, **v)
                        if ext: done[h]["asserts"], done[h]["self_test"] = self_test(code)
                    except ValueError as e: done[h] = dict(functional_status="FAIL", detail=f"no code: {e}")
                row.update(done[h])
                row["verdict"] = row["functional_status"] + ("" if not ext or row.get("self_test") == "through" else f", self_test: {row.get('self_test')}")
            tally.setdefault(key, []).append(row)
            out.write(json.dumps(row) + "\n")
for (run, group), rows in tally.items():
    right = [r for r in rows if r["verdict"] == "PASS"]
    print(f"{run} {group}: {len(right)} of {len(rows)} right" + "".join(f"\n    {r['label']} {r['task']}: {r['verdict']} {r.get('detail', '')} {'checks ' + str(r['failed_checks']) if r.get('failed_checks') else ''}" for r in rows if r["verdict"] != "PASS"))
print(len(done), "different answers graded with", grade.IMAGE)
