# Round two's veto on answers, check 1, the part on the cards: two conversations that agents had with the model, read from the first token on in every way of the frozen plan. Which ways, in which order, with which settings and as far as where: WHAT.runs, WHAT.env and the cuts in the bench’s folder `final`, all written and
# sealed by `fixed_final.py freeze`; nothing is decided in here, and nothing is judged: fixed_final.py does that (answers_judge.py has the rule), once this load has ended with 0. WHAT: common (the parent at the beginning and the end, each contestant, the chunks, the moved experts; 60 minutes), or a contestant
# with a setting that only the load of the model reads (12 minutes).
source /out/lib.sh
F=/bench/final W=${WHAT:?common, or a contestant}
for x in $(compgen -e | grep '^FNX_'); do unset "$x"; done   # env.sh's, hold.sh's: the engine gets the frozen environment and nothing else
while IFS= read -r x; do export "${x?}"; done < "$F/$W.env"
mapfile -t runs < "$F/$W.runs"
sha256sum "$F/$W.env" "$F/$W.runs" $F/{c,e}.cuts /bench/turns/whole/{c,e}.bin > /out/inputs.sha256
env | grep '^FNX_' | LC_ALL=C sort > /out/answers.env
for f in "${MODEL%-00001-of-*}"-*.gguf ${FNX_DSPARK:-} ${FNX_DS41_ENGRAM//,/ } ${FNX_EXPERT_ROUTES:-}; do [[ -e $f ]] && stat -L -c '%n %s %Y' "$f"; done | sort -u > /out/model.txt
LAB_LIMIT=${LAB_LIMIT:-4300} lab answers 192 "${runs[@]}"; rc=$?
say "== check 1, load $W: rc=$rc (it is judged outside)"
exit $rc
