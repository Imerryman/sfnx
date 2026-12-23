# What the second review round of PR39 wants seen on the cards, in one hold: a verdict a case (CHECK lines), and the script ends with 3 when one failed.
#   finding 2   ds41_dspark_test --placement 0 4: a draft's graphs recorded and played while others are at work on the same cards (no model)
#   finding 7   rare.sh as the tree has it: a stopped read parked and refused to all but reading on, parked lanes, ring tags that come round, cards with
#               room for four graphs and for none; then the drafter on another card (two loads). It ends with 0 whatever it found: looked at here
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
    bash serve/ds41/rare.sh > /out/rare.out 2>&1
    for x in rare parked; do
        rc=$(grep -oE "^$x rc=[0-9]+" /out/summary.txt | tail -1 | cut -d= -f2) wrong=$(grep -c FAILED "/out/$x.log") same=$(grep -c "parked and brought back.*the same bits" "/out/$x.log")
        verdict "finding 7, $x" "$(is test "$rc,$wrong,$same" = 0,0,1) (rc ${rc:-none}, $wrong comparisons failed, $same parked lanes came back the same)$(grep -h "FAILED\|parked and brought\|missing" "/out/$x.log" | cut -c1-180 | sed 's/^/; /' | tr -d '\n')"
    done
    stopped=$(grep -c "^ds41 bulk, stopped, parked and read on" /out/rare.log) short=$(grep -c "^ds41 bulk against windows" /out/rare.log) wrong=$(grep -c "bulk=.*FAILED" /out/rare.log)
    verdict "finding 7, a stopped read and a short last chunk" "$(is test "$stopped,$short,$wrong" = 1,1,0) ($stopped and $short of 1 and 1 compared, $wrong failed)"
    python3 serve/ds41/same_tokens.py /out/rare.log > /out/same.out; rc=$? runs=$(grep -c "; overall" /out/rare.log) streams=$(grep -oE "^[0-9]+ streams" /out/same.out | cut -d' ' -f1)
    verdict "finding 7, ring tags and full cards" "$(is test "$rc" = 0 -a "$runs" = 8 -a "${streams:-0}" -ge 20) (rc $rc, $runs of 8 runs): $(tail -1 /out/same.out)";;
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
