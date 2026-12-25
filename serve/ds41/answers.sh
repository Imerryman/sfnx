# Round two's veto on answers, check 1: the words that the model itself wrote in two agents' conversations, with each contestant's settings against the parent's. THE RULE stands at the head of answers_judge.py.
# The conversations are read from the first token on, as whole_context.sh does it: 121,000 and 127,000 tokens at once, then on to 180,000 in turns, and behind each read up to 128 tokens of the reply that the model gave there, by windows. Each of them is read so
#     parent    with the parent's settings, the experts where the load put them, as in all but `moved`, and none moves while words are judged: a set that keeps every bit changes no answer
#     NAME      with a contestant's settings over the parent's
#     chunks    as the parent, prompts in chunks of 2,048 rows: what a change that nobody would call a fault does
#     moved     as the parent, once bouts of writing have moved some 3,000 experts: what the contestants are measured by
# In /bench/final: parent.env (NAME=VALUE a line: the environment of the parent's engine in a scored load), and NAME.set (one line of NAME=VALUE) for each word of SETS. A setting that is read when the model is loaded can't be switched between two runs: LOAD=NAME makes a load of that
# set alone, for answers_judge.py OUT OUT2. One load: 4 minutes to load, 28 for the parent's three ways, 9 a set. Exit code: 0 every set passes, 1 one does not, 3 void, 4 the moved experts themselves come out odd: nobody is judged.
source /out/lib.sh
F=/bench/final T=/bench/turns/whole
while IFS= read -r x; do [[ $x == FNX_* && $x != *_REPLIES_* ]] && export "${x?}"; done < "$F/parent.env"
own=" FNX_MAX_CTX FNX_DS41_POOL_POSITIONS FNX_DS41_ADAPT FNX_DS41_ADAPT_RESET FNX_TURNS_FORCED "   # what this check sets itself, whatever a set says
[[ -z ${LOAD:-} ]] || for x in $(cat "$F/$LOAD.set"); do [[ $own == *" ${x%%=*} "* ]] || export "${x?}"; done
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_ADAPT=0 FNX_DS41_ADAPT_RESET=1 FNX_TURNS_FORCED=128
unset FNX_CPU_POOL_MIX
for c in c e; do python3 /bench/whole_cuts.py $T/$c.bin ${FROM:-120000} 4 /out/$c >> /out/summary.txt 2>&1 || { say "VOID: no cuts for $c: rc=3"; exit 3; }; done
sha256sum $T/c.bin $T/e.bin "$F"/parent.env $(for n in ${SETS:-} ${LOAD:-}; do echo "$F/$n.set"; done) >> /out/summary.txt; env | grep -E '^FNX_' | sort > /out/answers.settings.txt
runs=(); one() { runs+=("@FNX_TURNS_TABLE=/out/$1_$2.txt" "turns=$T/$1.bin,/out/$1.cuts,1,-"); }
with() {   # with CONVERSATION NAME: the set's settings, its run, and the parent's again
    local x n back=(); for x in $(cat "$F/$2.set"); do n=${x%%=*}; [[ $own == *" $n "* ]] && continue; runs+=("@$x"); back+=("@$n=${!n-}"); done
    one "$1" "$2"; runs+=("${back[@]}")
}
A=@FNX_DS41_ADAPT P=$H/h_lru.bin,$H/h_rust.bin ROWS=@FNX_DS41_BULK_ROWS was=${FNX_DS41_BULK_ROWS-}
if [[ -n ${LOAD:-} ]]; then one c "$LOAD"; one e "$LOAD"; names=$LOAD
else
    one c parent; for n in ${SETS:-}; do with c "$n"; done; runs+=("$ROWS=2048"); one c chunks; runs+=("$ROWS=$was")
    runs+=("${A}_RESET=0" "$A=1" "$P,$H/h_rust.bin" "$H/h_story.bin" "$P" "$A=0"); one c moved; one e moved; runs+=("${A}_RESET=1")
    runs+=("$ROWS=2048"); one e chunks; runs+=("$ROWS=$was"); for n in $(tac -s ' ' <<< "${SETS:-} " | tr -d '\n'); do with e "$n"; done; one e parent; names=${SETS:-}
fi
printf '%s\n' "${runs[@]}" > /out/answers.runs.txt
LAB_LIMIT=${LAB_LIMIT:-3700} lab answers 192 "${runs[@]}"; ran=$?
if [[ -n ${LOAD:-} ]]; then rc=0; say "$names: its tables are written, to be judged beside the parent's: answers_judge.py THAT_RUN THIS_RUN"
else python3 /bench/answers_judge.py /out > /out/answers.out 2>&1; rc=$?; cat /out/answers.out >> /out/summary.txt; fi
(( ran == 0 )) || { say "VOID: the lab's rc=$ran"; rc=3; }
say "== the answers: rc=$rc"
exit $rc
