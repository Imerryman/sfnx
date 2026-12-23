# What the second review round of PR39 wants seen on the cards, in one hold: a verdict a case (CHECK lines), and the script ends with 3 when one failed.
#   finding 2   ds41_dspark_test --placement 0 4: a draft's graphs recorded and played while others are at work on the same cards (no model)
#   finding 7   rare.sh as the tree has it (newer than a035df8, whose own could end well with parts missing): a stopped read parked and refused to all but
#               reading on, parked lanes, ring tags that come round, full cards; then the drafter on another card (two loads)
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
    verdict "finding 7, rare.sh" "$(is test "$rc" = 0) (rc $rc): $(tail -1 /out/rare.out | cut -c1-200)"
    for x in rare parked; do
        wrong=$(grep -c "NOT AS IT SHOULD BE" "/out/$x.same") said=$(tail -1 "/out/$x.same") same=$(grep -c "parked and brought back.*the same bits" "/out/$x.log") bad_=$(grep -c FAILED "/out/$x.log")
        verdict "finding 7, $x" "$(is test "$wrong,$same,$bad_" = 0,1,0 -a -n "$said") ($wrong wrong, $same of 1 lanes came back the same): $said$(grep -h "NOT AS IT SHOULD BE" "/out/$x.same" | head -4 | cut -c1-240 | sed 's/^/; /' | tr -d '\n')"
    done
    read -r stopped short tags full < <(for w in "^ds41 bulk, stopped, parked and read on" "^ds41 bulk against windows" "ring tags begun again [1-9]" "[1-9][0-9]* graphs refused\|full cards"; do grep -c "$w" /out/rare.log; done | tr '\n' ' '; echo)
    verdict "finding 7, what it is for took place" "$(is test "${stopped:-0}" -ge 1 -a "${short:-0}" -ge 1 -a "${tags:-0}" -ge 1 -a "${full:-0}" -ge 1) (a stopped read $stopped, a short last chunk $short, tags begun again $tags, full cards $full)";;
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
