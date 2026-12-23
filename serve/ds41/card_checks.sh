# What the second review round of PR39 wants seen on the cards, in one hold: a verdict a case (CHECK lines), and the script ends with 3 when one failed.
#   finding 2   ds41_dspark_test --placement 0 4: a draft's graphs recorded and played while others are at work on the same cards (no model)
#   finding 7   rare.sh as the tree has it: a stopped read parked and refused to all but reading on, parked lanes, ring tags that come round, cards with
#               room for four graphs and for none; then the drafter on another card (two loads). Its exit code counts, and its logs are read here once
#               more: every part has to be there, and every stream as long as the first with its prompt (a035df8's could end well with parts missing)
#   finding 1   the server (provoke.py): a prompt that fills its last page beside a writer, a page store that runs out; and the two cases of round 1
# PARTS: some of "placement rare server". CASES: some of the server's. 35 minutes; five more for each engine the server's cases bring down.
source /out/lib.sh
bad=0
verdict() { say "CHECK $1: $2"; [[ $2 == passed* ]] || bad=1; }
is() { "$@" && echo passed || echo FAILED; }

for part in ${PARTS:-placement rare server}; do case $part in
placement)
    timeout 300 bin/ds41_dspark_test --placement 0 4 > /out/placement.log 2>&1; rc=$?
    verdict "finding 2, placement" "$(is test "$rc" = 0) (rc $rc): $(tail -1 /out/placement.log | cut -c1-200)";;
rare)
    bash serve/ds41/rare.sh > /out/rare.out 2>&1; rc=$?
    verdict "finding 7, rare.sh's own verdict" "$(is test "$rc" = 0) (rc $rc)"
    for x in rare parked; do
        rc=$(grep -oE "^$x rc=[0-9]+" /out/summary.txt | tail -1 | cut -d= -f2) wrong=$(grep -c FAILED "/out/$x.log") same=$(grep -c "parked and brought back.*the same bits" "/out/$x.log")
        verdict "finding 7, $x" "$(is test "$rc,$wrong,$same" = 0,0,1) (rc ${rc:-none}, $wrong comparisons failed, $same parked lanes came back the same)$(grep -h "FAILED\|parked and brought\|missing" "/out/$x.log" | cut -c1-180 | sed 's/^/; /' | tr -d '\n')"
    done
    stopped=$(grep -c "^ds41 bulk, stopped, parked and read on" /out/rare.log) short=$(grep -c "^ds41 bulk against windows" /out/rare.log) wrong=$(grep -c "bulk=.*FAILED" /out/rare.log)
    verdict "finding 7, a stopped read and a short last chunk" "$(is test "$stopped" -ge 1 -a "$short" -ge 1 -a "$wrong" = 0) ($stopped and $short compared, $wrong failed)"
    python3 - /out/rare.log > /out/same.out 2>&1 <<'PY'; rc=$?
import re, sys
env, first, runs, bad = {}, {}, [], []   # runs: [name, lanes, temperature, {lane: ids}]
for l in open(sys.argv[1], errors="replace"):
    if m := re.match(r"lanes_decode set (\w+)=(.*)", l): env[m[1]] = m[2].strip()
    elif (m := re.match(r"lanes_decode (\S+) \((\d+) lanes?(?:, \d+ groups? interleaved)?\): prompts read", l)) and "; overall" in l: runs.append([m[1], int(m[2]), env.get("FNX_BDECODE_TEMP") or "0", {}])
    elif (m := re.match(r"lanes_decode ids lane=(\d+):(.*)", l)) and runs: runs[-1][3][int(m[1])] = m[2].split()
for k, (name, lanes, temp, got) in enumerate(runs, 1):
    if len(got) != lanes: bad.append(f"run {k}: {len(got)} of {lanes} streams")
    for lane, ids in got.items():
        want = first.setdefault((name, lane, temp), ids)
        if ids != want: bad.append(f"run {k}, lane {lane}: {len(ids)} tokens against {len(want)}, other from {next((i for i, (a, b) in enumerate(zip(want, ids)) if a != b), min(len(ids), len(want)))}")
size = [len(v) for v in first.values()] or [0]
if min(size) < 60: bad.append(f"an answer of {min(size)} tokens")
if len(runs) < 8: bad.append(f"only {len(runs)} runs")
print(f"{len(runs)} runs, {sum(len(r[3]) for r in runs)} streams, {min(size)} to {max(size)} tokens each; " + ("; ".join(bad[:5]) or "every arm wrote the same"))
sys.exit(bool(bad))
PY
    verdict "finding 7, the same tokens in every arm" "$(is test "$rc" = 0) (rc $rc): $(tail -1 /out/same.out | cut -c1-400)";;
server)
    fast_serve
    unset FNX_CPU_POOL_MIX   # not proven yet
    export FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=65536 FNX_DS41_SERVER_PIPE=1 SERVE_LIMIT=1000
    cases=${CASES:-edge full parked shorter}
    python3 /bench/served_steps.py provoke "3000:python3 /bench/provoke.py $cases"
    say "provoke rc=$?"
    for c in $cases; do
        good=$(grep -c "^provoke $c: ok" /out/summary.txt) wrong=$(grep -c "^provoke $c: FAILED" /out/summary.txt)
        case $c in edge|full) of="finding 1";; *) of="round 1";; esac
        verdict "$of, $c" "$(is test "$good" -ge 1 -a "$wrong" = 0) ($good right, $wrong wrong)$(grep "^provoke $c: FAILED" /out/summary.txt | head -1 | cut -c1-260 | sed 's/^/; /')"
    done;;
*) verdict "$part" "FAILED: no such part";;
esac; done
grep "^CHECK" /out/summary.txt > /out/checks.txt
exit $(( bad ? 3 : 0 ))
