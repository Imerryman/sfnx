# Drawn drafts on the cards (docs/ds41-drawn-drafts.md), 12 minutes. First a card each: the draw and the rows it is judged with, on DSpark's own weights; beside it whatever the build
# brings as bin/ds41_dspark_undone*, the same program with one thing undone, which has to fail. Then three loads of the lab: what streams write with the switch off, by the engine
# before it (bin/fnx_run_before, where the build brings it) and by this one, greedy and at temperatures: the same tokens. Last the switch on: greedy streams the same tokens once
# more, and the log of the drawn ones (odds.txt, odds.md). Ends with 0 when all that is so.
source "${OUT:-/out}/lib.sh"
fast_engine; fast_load
export DS41_MODELS=$MODELS
export FNX_BDECODE_IDS=1 FNX_BDECODE_TEMP=0 FNX_BDECODE_EOS=0 FNX_BDECODE_SEED=42 FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=65536 FNX_DS41_ADAPT=0 FNX_PIPE_GROUPS=2
bad=0 before=bin/fnx_run_before
[[ ${REHEARSAL:-0} == 1 ]] && before=bin/fnx_run   # (rehearse.sh's stand-in is a lab under that name only)
wrong() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"
one() { CUDA_VISIBLE_DEVICES=$1 timeout 500 "$2" --draw > "$OUT/${2##*/}.log" 2>&1; echo $? > "$OUT/${2##*/}.rc"; }
one "${C[0]}" bin/ds41_dspark_test &
n=1; for f in bin/ds41_dspark_undone*; do [[ -x $f ]] && { one "${C[n]}" "$f" & n=$((n + 1)); }; done
wait
[[ $(< "$OUT/ds41_dspark_test.rc") == 0 ]] || wrong "the draw on the card: $(grep -m1 FAIL "$OUT/ds41_dspark_test.log")"
grep "a pass for two lanes\|draws from\|checks" "$OUT/ds41_dspark_test.log" | cut -c1-200 >> "$OUT/summary.txt"
for f in "$OUT"/ds41_dspark_undone*.rc; do
    [[ -e $f ]] || continue
    [[ $(< "$f") != 0 ]] && say "$(basename "$f" .rc) fails, as it has to: $(grep -m1 "FAIL\|exceed" "${f%.rc}.log" | cut -c1-150)" || { [[ ${REHEARSAL:-0} == 1 ]] || wrong "$(basename "$f" .rc) passes"; }
done
two=$H/h_lru.bin,$H/h_rust.bin three=$H/h_lru.bin,$H/h_rust.bin,$H/h_review.bin
greedy=("$two" "$three")   # five streams
fixed=(@FNX_BATCH_FIXED=3 @FNX_BDECODE_TEMP=1 "$two" "$three" @FNX_BDECODE_TEMP=0.6 "$two")   # seven; three drafts each: a plan by measured times may change with the load, and with it which random number goes where
run() {   # run PROGRAM NAME RUN...: lib.sh's lab by another program
    local program=$1 name=$2 t0=$SECONDS rc; shift 2
    timeout 500 stdbuf -oL "$program" "$MODEL" lanes_decode block 320 "$@" > "$OUT/$name.log" 2> "$OUT/$name.err"; rc=$?
    say "$name rc=$rc $((SECONDS - t0)) s"; (( rc == 0 )) || wrong "$name ended with $rc: $(grep -im1 "error\|throw\|exceed" "$OUT/$name.err" | cut -c1-200)"
    grep "^lanes_decode ids" "$OUT/$name.log" > "$OUT/$name.ids"
}
same() {   # same A B N: the first N streams of both
    [[ $(head -"$3" "$OUT/$1.ids" | wc -l) == "$3" ]] && cmp -s <(head -"$3" "$OUT/$1.ids") <(head -"$3" "$OUT/$2.ids") && say "$1 and $2: the same tokens in $3 streams" || wrong "$1 and $2 write different tokens"
}
if [[ -x $before ]]; then run $before before "${greedy[@]}" "${fixed[@]}"; fi
run bin/fnx_run off "${greedy[@]}" "${fixed[@]}"
if [[ -e $OUT/before.ids ]]; then same before off 12; fi
export FNX_DS41_DRAW=1 FNX_DRAFT_ODDS=$OUT/odds.txt
run bin/fnx_run on "${greedy[@]}" @FNX_BDECODE_TEMP=1 "$two" "$three"
same off on 5
if [[ ${REHEARSAL:-0} != 1 ]]; then   # (the stand-in draws nothing and writes no log)
    cmp -s <(sed -n 6,10p "$OUT/off.ids") <(sed -n 6,10p "$OUT/on.ids") && wrong "the switch does nothing"
    python3 serve/ds41/draft_odds.py "$OUT/odds.txt" > "$OUT/odds.md" 2>&1 || wrong "the log: $(tail -1 "$OUT/odds.md")"
    grep -q "^d " "$OUT/odds.txt" || wrong "no drawn drafts in the log"
    grep -h "Does the log fit\|The share" "$OUT/odds.md" >> "$OUT/summary.txt"
    grep -q "IT DOES NOT" "$OUT/odds.md" && wrong "drawn drafts do not stand as often as their distributions say"
fi
for r in before off on; do grep -h "tok/s" "$OUT/$r.log" 2> /dev/null | sed "s/^/$r: /" | cut -c1-200; done >> "$OUT/summary.txt"
(( bad )) && say "drawn: NOT AS IT SHOULD BE" || say "drawn: all as it should be"
exit $bad
