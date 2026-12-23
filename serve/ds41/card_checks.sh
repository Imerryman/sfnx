# What the second review round of PR39 wants seen on the cards, in one hold: a verdict a case (CHECK lines), and the script ends with 3 when one failed.
#   finding 2   ds41_dspark_test --placement 0 4: a draft's graphs recorded and played while others are at work on the same cards (no model)
#   finding 7   rare.sh as the tree has it: a stopped read parked and refused to all but reading on, parked lanes, ring tags that come round, cards with
#               room for four graphs and for none; then the drafter on another card (two loads). Its exit code counts, and its logs are read here once
#               more: every part has to be there, and every stream as long as its first answer (a035df8's could end well with parts missing)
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
    verdict "finding 7, a stopped read and a short last chunk" "$(is test "$stopped,$short,$wrong" = 1,1,0) ($stopped and $short of 1 and 1 compared, $wrong failed)"
    python3 - /out/rare.log > /out/same.out 2>&1 <<'PY'; rc=$?
import re, sys
first, lens, runs, streams, bad, names = {}, {}, 0, 0, [], []
for l in open(sys.argv[1], errors="replace"):
    if (m := re.match(r"lanes_decode (\S+) \((\d+) lanes?\)", l)) and "; overall" in l: names, runs = re.split("[,>]", m[1]), runs + 1
    elif m := re.match(r"lanes_decode ids lane=(\d+):(.*)", l): lens.setdefault(runs, []).append((int(m[1]), m[2].split(), list(names)))
for r, got in sorted(lens.items()):
    for lane, ids, _ in got:
        streams += 1
        want = first.setdefault((len(got), lane), ids)
        if ids != want: bad.append(f"run {r} of {len(got)} streams, lane {lane}: {len(ids)} tokens against {len(want)}, other from {next((i for i, (a, b) in enumerate(zip(want, ids)) if a != b), min(len(ids), len(want)))}")
short = [len(v) for v in first.values() if len(v) < 60]
print(f"{runs} runs, {streams} streams, {min(map(len, first.values()), default=0)} to {max(map(len, first.values()), default=0)} tokens each; " + ("; ".join(bad[:4]) if bad else "every arm wrote the same") + (f"; answers of only {short}" if short else ""))
sys.exit(bool(bad or short or runs != 8 or streams != 20))
PY
    verdict "finding 7, ring tags and full cards" "$(is test "$rc" = 0) (rc $rc): $(tail -1 /out/same.out | cut -c1-400)";;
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
