# The card time of a decode window (FNX_DS41_WINDOW_FAST, docs/ds41-window.md):
#   the kernels' own tests and times on the cards, without a model (three minutes);
#   PARTS=sets, a lab of 22 minutes: today's settings, all of the new ones, and all but one, as one that has to go would leave them. Every one of these arms scores a text in windows of
#   1 to 16 rows. A story, Rust, two and three writers of code, two windows on their way, a prompt of 128,000 tokens, alone and beside a short one, a temperature above 0, rings cleared on
#   the way, no graphs;
#   PARTS=alone, 20 minutes: one setting at a time, the text scored with each; rings cleared on the way, no graphs; a prompt read in windows of 32 rows, one read in bulk beside a stream, experts that move; every kernel's times
#   in a window, traced (BENCH/libtracer.so, where there is one); and last a card that begins a window 12 s after the others: the lab has to end there, without a token of that window;
#   PARTS=more, 22 minutes: the six settings behind the eight (WIN_MORE), all on top of all eight, and all but one; two groups, the long text and three writers with and without them.
#   BUT=NAME,NAME: which to leave out one at a time; none: 16 minutes. WITH=FNX_NAME=VALUE,...: settings of another part of the engine that one arm more has on top of them.
#   PARTS=rest, 13 minutes: with all fourteen (and WITH) what PARTS=alone does with the eight, and a temperature of 0.6: a prompt in windows of 32 rows, one read in bulk beside a stream, experts that move, the ring's tags
#   beginning again, no graphs, and the card that comes late (LATE=CARD,WINDOW: another than 1,40; with ASK_NARROW it has to be one that asks the CPU, 3 on 32/32/16/16 GB).
#   SAME=NAME,NAME: window settings on top that may change nothing: not a bit of the scores, not a token of the greedy texts, and not a token of a sampled pair, which draws by its windows. WITH's come behind
#   them, everything once more with those on; there the sampled pair is held to nothing (another draft pass, another plan), it only has to come to its end.
#   ROUNDED=1: WITH has a setting that adds in another order (FNX_DS41_ANSWER_SUM). Then its scores are judged by their distance from today's: KL (0.0003 nats a place) and FIRST (0.995 of the first choices). They may not be the same bits: that setting would not have been on.
#   PARTS=store, 17 minutes, all fourteen (and WITH) in every arm; Rust, two writers in one group and in two, three writers; the texts once with today's settings before them.
#     How the CPU's answer comes, with experts that stay where they are: as today; the pool adds its two parts up (FNX_DS41_ANSWER_SUM); with it two cards fetch half each from 5 rows on
#     (FNX_DS41_ANSWER_HALVES); that alone, from 3; the first three once more.
#     Experts that move: neither; FNX_DS41_STORE; with it FNX_DS41_SHARED_FIRST; with it FNX_DS41_SUM_PARTS; that one alone; none of them with one expert read ahead a layer (FNX_DS41_WARM) and with none;
#     neither again; and the store with what comes next.
#     Who asks the CPU, and how, experts at rest again: a narrow card (FNX_DS41_ASK_NARROW); it, behind one release (FNX_DS41_ONE_FENCE); that alone; neither.
#     Then the pool's service with its own memory kept in the caches (FNX_DS41_POOL_NEAR; what a request takes beside the experts stands in window.err: mailbox_us less dispatch_us), and all of these with the
#     answer in one part.
#     The store, the parts' sum and SUM_PARTS add in another order: texts may differ, and their scores (kl-*.lgr against kl-fixed.lgr and kl-base.lgr) are for a comparison by their distance.
# It ends with 0 only if every test passed and every run came, with the settings, tokens, scores and sizes it was asked for. Where a test fails its setting stays out of the lab, with
# what needs it, and the end is 1 all the same. So is a lab that ran out of time (HOLD: the seconds there are).
# ONLY=tests: the first part alone; another lab can ask that before it turns the settings on. SKIP=NAME,NAME (or SKIP=none): no tests, the lab without those settings.
# A run costs 10 seconds before its first token: an Engine of its own, and with it the drafter's 9 GB. The experts stay where the load put them: with the same bits every arm runs
# the same windows.
source /out/lib.sh
bad=0; miss() { say "NOT AS IT SHOULD BE: $*"; bad=1; }
[[ -n ${SKIP:-} && ${ONLY:-} == tests ]] && { miss "SKIP leaves the tests out, ONLY=tests asks for nothing else"; exit 2; }
[[ ${PARTS:=sets} =~ ^(sets|alone|sets,alone|more|rest|store)$ ]] || { miss "PARTS=$PARTS"; exit 2; }
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"; echo "$CUDA_VISIBLE_DEVICES" > /out/cards.txt; n=${#C[@]} four=$(IFS=,; echo "${C[*]:0:4}") rest=$(IFS=,; echo "${C[*]:4}")
pre=FNX; pre+=_DS41_   # (hold.sh looks up every whole name it finds in here; the ones put together below are the sources' own)
settings="RING ROUTER16 SMALL_CODE MERGE ENGRAM_SHARE SHARE SCORE_SHARE SUM_HALVES"
extras="WITNESS_APART SHARED_PLANES LOADS_FIRST WEIGHTS_ONCE SHARE_ONE LEAN_ATTENTION"   # (off but in PARTS=more)
declare -A needs=([SHARE]="RING MERGE ROUTER16" [SCORE_SHARE]="MERGE" [WITNESS_APART]="RING" [SHARED_PLANES]="SUM_HALVES" [LOADS_FIRST]="SUM_HALVES"
    [WEIGHTS_ONCE]="ROUTER16 SMALL_CODE LOADS_FIRST SHARED_PLANES" [SHARE_ONE]="SHARE" [LEAN_ATTENTION]="MERGE")   # (the engine refuses one without the ones it stands on)
off=" ${SKIP:-} "; off=${off//,/ }; off=${off/ none / }
for k in $off; do [[ " $settings $extras " == *" $k "* ]] || { miss "SKIP=$k is no setting"; exit 2; }; done
t() { local n=$1 v=$2 rc; shift 2; CUDA_VISIBLE_DEVICES=$v timeout 300 "$@" > "/out/$n.log" 2>&1; rc=$?; echo $rc > "/out/$n.rc"; say "$n rc=$rc"; }
passed() {   # LOG, or LOG:PART where a test has a verdict for each part: the program ended well and says how many comparisons it made, or that part does; none is no verdict
    local x; for x; do
        if [[ $x == *:* ]]; then grep -qE "_test ${x#*:}: PASS \([1-9][0-9]* checks\)" "/out/${x%:*}.log" || return 1
        else [[ $(< "/out/$x.rc") == 0 ]] && grep -qE "_test: (PASS \([1-9][0-9]* checks\)|[1-9][0-9]* checks, 0 failed)" "/out/$x.log" || return 1; fi
    done
}
if [[ -z ${SKIP:-} ]]; then
    # three chains, none waiting for another: the first stage's cards together, the others each alone and then together
    several() { t ring$1 "$2" bin/ds41_ring_test $3; t share$1 "$2" bin/ds41_share_test $3; t more$1 "$2" bin/ds41_share_test $3 more; t picks$1 "$2" bin/ds41_pick_share_test $3; }
    { t merge "$four" bin/ds41_merge_test   # merged kernels, a boundary with a loop, the shared Engram: the bits of what they stand for
      several 4 "$four" 4; } &
    { { t attn "${C[4]}" bin/ds41_attn_test; t dense "${C[4]}" bin/ds41_dense_test; t drafts "${C[4]}" bin/ds41_dense_test drafts   # scores and picks by context; the projections, their sums by halves
        t order "${C[4]}" bin/ds41_kern_test order; } &   # requests, taken the moment their number shows
      { t kern "${C[5]}" bin/ds41_kern_test   # the router from 16-bit weights, and its short form
        t mxs "${C[5]}" bin/ds41_mxs_test     # the experts, their sums by halves
        t code "${C[5]}" bin/ds41_code_test; t chain "${C[5]}" bin/ds41_dspark_test --no-model; } &   # what a kernel costs for coming after others
      wait; several b "$rest" $((n - 4)); } &
    wait
    cat /out/{merge,ring4,ringb,share4,shareb,more4,moreb,picks4,picksb}.log 2> /dev/null | grep -E " us|PASS|FAIL|error|never comes|comes .* late" | cut -c1-230 >> /out/summary.txt
    cat /out/{code,mxs,order,dense}.log 2> /dev/null | grep -E "  T=|side stream|by halves|failed|FAIL" | cut -c1-230 >> /out/summary.txt
    grep -h "rows seen" /out/attn.log >> /out/summary.txt; grep -h "  T=.*boundary\|failed" /out/kern.log | cut -c1-420 >> /out/summary.txt
    while read -r k logs; do passed $logs || { off+="$k "; miss "$k failed its test: not in the lab"; }; done <<< "RING ring4 ringb
MERGE merge:layers attn
ENGRAM_SHARE merge:engram
ROUTER16 kern
SMALL_CODE merge:small kern
SUM_HALVES mxs dense
WITNESS_APART ring4 ringb more4 moreb
SHARED_PLANES mxs
LOADS_FIRST dense
WEIGHTS_ONCE dense mxs kern merge:small more4 moreb
SHARE_ONE more4 moreb
LEAN_ATTENTION merge:lean
SHARE share4 shareb
SCORE_SHARE picks4 picksb"
    for x in merge attn dense order kern mxs ring4 ringb share4 shareb more4 moreb picks4 picksb drafts chain; do passed $x || miss "the test $x"; done   # (all of each, whatever setting it is about)
    [[ $(< /out/code.rc) == 0 ]] || miss "the program code"
    [[ ${ONLY:-} == tests ]] && { say "tests: $((bad)) is the end"; exit $bad; }
fi
for turn in 1 2 3; do for k in "${!needs[@]}"; do for x in ${needs[$k]}; do [[ $off == *" $x "* && $off != *" $k "* ]] && { off+="$k "; say "$k needs $x: not in the lab"; }; done; done; done   # (one that is out takes along what stands on it, and that what stands on that)
all=; for k in $settings; do [[ $off == *" $k "* ]] || all+=" $k"; done
say "settings in the lab:$all"; [[ -n $all ]] || { miss "no setting is left"; exit 1; }
# A clean start. What a run depends on stands in here, in lib.sh and in env.sh, or is given for the whole load by one of these names. Anything else that is set around the lab would be in every arm, and none would
# say so: a temperature, and the runs that are to be greedy have nothing greedy before them to be held to
load="FNX_STAGES FNX_DSPARK_DEVICE FNX_EXPERT_ROUTES ${pre}DRAFT_CARDS" foreign=0
plain=$(env -i PATH="$PATH" PREFIX="${PREFIX:-}" MODELS="${MODELS:-}" bash -c '. /out/env.sh; env' | grep '^FNX_')
while IFS= read -r v; do
    grep -qxF -- "$v" <<< "$plain" && continue
    if [[ " $load " == *" ${v%%=*} "* ]]; then say "for the whole load: $v"; else miss "$v is set around the lab, for every arm: name it in SAME or WITH"; foreign=1; fi
done < <(env | grep '^FNX_' | LC_ALL=C sort)
[[ $foreign == 0 ]] || exit 2
fast_engine; fast_load
export FNX_DS41_ADAPT=$([[ $PARTS == *alone || $PARTS == rest || $PARTS == store ]] && echo 1 || echo 0) FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=1 FNX_DS41_PHASE_TIMING=1 FNX_DS41_CPU_TRACE_CALLS=4096 FNX_DS41_BUSY=1
# off in every arm that does not turn them on again, whatever the lab was started with: the settings around the window's own, and all that SAME and WITH name
apart="@${pre}ASK_NARROW=0 @${pre}ONE_FENCE=0 @${pre}ANSWER_SUM="; for x in ${SAME//,/ }; do apart+=" @$pre$x=0"; done; for x in ${WITH//,/ }; do apart+=" @${x%%=*}="; done
arm() {   # these settings on, the others off
    local k v; echo "@FNX_DS41_ADAPT=0 @FNX_DS41_ADAPT_RESET=1 @${pre}WINDOW_FAST=2 $apart"   # (any set that can work: which ones an engine takes without it is what this lab is to say)
    for k in $settings $extras; do [[ " $* " == *" $k "* ]] && v=1 || v=0; [[ $k == RING ]] && v=$((v ? 3 : 1)); echo "@$pre$k=$v"; done
}
has() { [[ " $all " == *" $1 "* ]]; }
one() { has $1 && echo "$(arm ${needs[$1]:-} $1) ${*:2}"; }   # on top of what it needs
but() {   # all but this one and what needs it
    has $1 || return
    local k set=; for k in $all; do [[ $k == "$1" || " ${needs[$k]:-} " == *" $1 "* ]] || set+=" $k"; done; echo "$(arm $set) ${*:2}"
}
# a lab with the cards' power beside it, five times a second (NAME.power), and when each of its lines came (NAME.times): kernels that wait take the time of kernels that
# compute, and few of their watts. Its exit code is the lab's
watched() {
    local name=$1 n=0 l new p q rc; shift; : > /out/$name.log
    if command -v nvidia-smi > /dev/null; then nvidia-smi --query-gpu=timestamp,uuid,power.draw,utilization.gpu,clocks.sm --format=csv,noheader,nounits -lms 200 > /out/$name.power 2>&1 & p=$!; fi
    while :; do
        mapfile -s $n -t new < /out/$name.log; n=$((n + ${#new[@]}))
        for l in "${new[@]}"; do [[ $l == *overall* || $l == "lanes_decode set"* ]] && echo "$EPOCHREALTIME ${l:0:150}"; done
        sleep .1
    done > /out/$name.times & q=$!
    lab $name "$@"; rc=$?; sleep .3; kill $q $p 2> /dev/null
    return $rc
}
S="$H/h_story.bin" R="$H/h_rust.bin" P="$H/h_lru.bin,$H/h_rust.bin" L=/bench/long/l_128k.bin
G="@FNX_PIPE_GROUPS=2 $P @FNX_PIPE_GROUPS=1" Q="$S $R $P" three="$P,$H/h_rust.bin" mixed="$R,$L" warm="@FNX_BDECODE_TEMP=0.6 $P @FNX_BDECODE_TEMP=0"
scores() { echo "logits=ref/ds41_code2048.bin,last:680,0,/out/scores-$1.lgr"; }   # the last 680 tokens of a text in windows of 1, 2 .. 16 rows by turns: the 64 best scores of every place
rare="@FNX_DS41_RING_TAGS=64 $S @FNX_DS41_RING_TAGS= @FNX_DS41_GRAPH_LIMIT=0 $R @FNX_DS41_GRAPH_LIMIT="   # rings cleared on the way (the text needs more windows than that: Rust's has 51, the story 141); no graphs
# (the texts' Engram rows come from the disk the first time: that run of a text is no reference for the time)
runs="$(arm) $Q $(scores today)"
if [[ $PARTS == sets* ]]; then
    runs+=" $G $L $warm $(arm $all) $Q $G $L $(scores all) $warm $three $mixed $rare $(arm) $three $mixed $Q"
    for k in $settings; do runs+=" $(but $k $P $(scores but-$k))"; [[ $k == SCORE_SHARE ]] && has $k && runs+=" $L"; done
    runs+=" $(arm $all) $Q $(arm) $Q"
fi
other="@FNX_DS41_BULK_ROWS=0 $H/h_long_py.bin @FNX_DS41_BULK_ROWS=4096 @FNX_DS41_BULK_BESIDE=8 $R>/bench/long/l_13584.bin @FNX_DS41_BULK_BESIDE="
other+=" @FNX_DS41_ADAPT_CHECK=40 @FNX_DS41_ADAPT=1 $R $P @FNX_DS41_ADAPT=0 @FNX_DS41_ADAPT_CHECK="   # (experts that move: 40 of them are held to the file, evenly spread; when they move may differ)
if [[ $PARTS == *alone ]]; then
    for k in $settings; do runs+=" $(one $k $Q $(scores one-$k))"; done
    runs+=" $(arm) $Q $(arm $all) $Q $rare $three $(arm) $three"
    runs+=" $other $(arm $all) $other"
    if [[ -e /bench/libtracer.so ]]; then   # it records while the gate is there: over the last four runs (what comes after it runs 0.4 to 0.9 ms a window longer)
        export CUDA_INJECTION64_PATH=/bench/libtracer.so CUPTI_TRACE_OUT=/out/trace CUPTI_TRACE_GATE=/out/trace.on
        before=$(tr ' ' '\n' <<< "$runs" | grep -vc '^@\|^$\|^logits='); echo "$before 4" > /out/traced.txt; runs+=" $(arm $all) $S $P $(arm) $S $P"
        seen() { local x; until x=$(grep -c overall /out/window.log 2> /dev/null); (( ${x:-0} >= $1 )); do sleep .1; done; }
        (seen $before; touch /out/trace.on; seen $((before + 4)); rm -f /out/trace.on) & gate=$!
    fi
    who=1,40 late="$(arm $all) @FNX_DS41_LATE_CARD=1,40 @FNX_PIPE_GROUPS=2 $P"   # (the card and its window: the check gets them from here, too)
fi
more=; for k in $extras; do [[ $off == *" $k "* ]] || more+=" $k"; done
with=; without=; for x in ${WITH//,/ }; do with+=" @$x"; without+=" @${x%%=*}="; done
same=; for x in ${SAME//,/ }; do same+=" @$pre$x=1"; done; [[ -z $same || $PARTS == rest ]] || { miss "SAME is for PARTS=rest"; exit 2; }
if [[ $PARTS == more ]]; then
    runs="$(arm) $Q $L $(scores today) $(arm $all) $Q $(scores all) $(arm $all $more) $Q $(scores more)${with:+$with $Q $(scores with)} $G $L $three$without $(arm $all) $G $L $three"
    [[ -n ${BUT:-} ]] || BUT=$more
    for k in $more; do
        [[ " ${BUT//,/ } " == *" $k "* ]] || continue
        set=; for x in $more; do [[ $x == "$k" || " ${needs[$x]} " == *" $k "* ]] || set+=" $x"; done; runs+=" $(arm $all $set) $Q $(scores more-but-$k)"
    done
    runs+=" $(arm $all) $Q $(arm $all $more)$with $Q @FNX_DS41_RING_TAGS=64 $S @FNX_DS41_RING_TAGS=$without"
    runs+=" $(arm) $Q $G $L $three"   # (today's times: its runs at the beginning read their texts' Engram rows from the disk)
fi
if [[ $PARTS == rest ]]; then   # what PARTS=alone does with the eight, with all fourteen
    with_scores=$(scores with); [[ ${ROUNDED:-0} == 0 ]] || with_scores=${with_scores/scores-with/kl-with}
    runs="$(arm) $Q $warm $(scores today) $other $(arm $all $more) $warm${same:+$same $Q $warm $(scores same)}$with $Q${with:+ $warm} $with_scores $other $rare"
    who=${LATE:-1,40} late="$(arm $all $more)$same$with @FNX_DS41_LATE_CARD=${LATE:-1,40} @FNX_PIPE_GROUPS=2 $P"
fi
if [[ $PARTS == store ]]; then
    X="$R $P $G $three"; kl() { echo "logits=ref/ds41_code2048.bin,last:680,0,/out/kl-$1.lgr"; }
    answer="$X @FNX_DS41_ANSWER_SUM=1 $X @FNX_DS41_ANSWER_HALVES=5 $X @FNX_DS41_ANSWER_SUM= @FNX_DS41_ANSWER_HALVES="
    runs="$(arm) $R $P $(scores today) $(arm $all $more)$with $(kl fixed) @FNX_DS41_ANSWER_SUM=1 $(kl answer) @FNX_DS41_ANSWER_SUM= $answer @FNX_DS41_ANSWER_HALVES=3 $X @FNX_DS41_ANSWER_HALVES= $answer"
    runs+=" @FNX_DS41_ADAPT=1 $X $(kl base) @FNX_DS41_STORE=${STORE:-520} $X $(kl store) @FNX_DS41_SHARED_FIRST=1 $X $(kl first) @FNX_DS41_SHARED_FIRST="
    runs+=" @FNX_DS41_SUM_PARTS=1 $X $(kl parts) @FNX_DS41_STORE= $P $three @FNX_DS41_SUM_PARTS= @FNX_DS41_WARM=1 $P $three @FNX_DS41_WARM=0 $X @FNX_DS41_WARM=${FNX_DS41_WARM:-3} $X"
    runs+=" @FNX_DS41_STORE=${STORE:-520} @FNX_DS41_ASK_NARROW=1 @FNX_DS41_ONE_FENCE=1 $X @FNX_DS41_STORE= @FNX_DS41_ADAPT=0 @FNX_DS41_ONE_FENCE= $X @FNX_DS41_ONE_FENCE=1 $X @FNX_DS41_ASK_NARROW= $X @FNX_DS41_ONE_FENCE= $X"
    runs+=" @FNX_DS41_POOL_NEAR=1 $X @FNX_DS41_ASK_NARROW=1 @FNX_DS41_ONE_FENCE=1 @FNX_DS41_ANSWER_SUM=1 $X"
fi
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=${POSITIONS:-262144}
python3 serve/ds41/window_check.py list 192 $runs > /out/asked.txt; say "$(wc -l < /out/asked.txt) runs asked for (asked.txt)"
LAB_LIMIT=$((${HOLD:-1680} - SECONDS - 40)) watched window 192 $runs ${late:-}; rc=$?
if [[ -z ${late:-} ]]; then [[ $rc == 0 ]] || miss "the lab ended with $rc (124: out of time)"
else   # the last run has to fail, for its own reason, and to leave nothing
    [[ $rc == 1 ]] && grep -q "fnx_run: .*P2P sum timed out" /out/window.err || miss "a card that is late: the lab ended with $rc, not with 1 and \"P2P sum timed out\""
    [[ $(sed -n '/^lanes_decode set FNX_DS41_LATE_CARD=/,$p' /out/window.log | grep -c "prompts read in\|ids lane=") == 0 ]] || miss "a card that is late: its run came to an end"
fi
[[ -n ${gate:-} ]] && kill $gate 2> /dev/null; gzip -1 /out/trace.*.csv 2> /dev/null
same=0
for f in $(tr ' ' '\n' <<< "$runs" | grep -oE '/out/scores-[^ ]*' | sort -u); do
    if [[ -s /out/scores-today.lgr ]] && cmp -s /out/scores-today.lgr "$f"; then same=$((same + 1)); else miss "a given text's scores, ${f##*/scores-}: not today's, or not there"; fi
done
[[ $PARTS == store ]] || say "a given text's scores: the same bits in $same arms, today's among them"
python3 serve/ds41/table.py /out window >> /out/summary.txt
grep busy /out/window.log | cut -c1-260 >> /out/summary.txt
if [[ ${ROUNDED:-0} != 0 ]]; then
    if cmp -s /out/scores-today.lgr /out/kl-with.lgr; then miss "the scores with WITH's settings are today's to the last bit: what should add in another order was not on, or was on for both"; fi
    python3 serve/ds41/judge.py --limit ${KL:-0.0003},${FIRST:-0.995} - /out/scores-today.lgr /out/kl-with.lgr > /out/judge.txt 2>&1 || miss "the scores with WITH's settings are too far from today's, or not there"
    sed -e 's#/out/##g' -e 's#\.lgr##g' /out/judge.txt | cut -c1-200 >> /out/summary.txt
fi
python3 serve/ds41/window_check.py /out window 192 ${who:+late=$who} $runs ${late:-} >> /out/summary.txt || miss "the settings or the windows of the lab"
python3 serve/ds41/same_tokens.py /out/window.log 192 $runs >> /out/summary.txt || miss "the lab's runs: what of them stands above"
say "window: $([[ $bad == 0 ]] && echo "all as it should be" || echo "NOT AS IT SHOULD BE")"
exit $bad
