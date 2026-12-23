# The card time of a decode window (FNX_DS41_WINDOW_FAST, docs/ds41-window.md), in 28 minutes:
#   the kernels' own tests and times on the cards, without a model (two minutes). A setting whose test fails stays out of the rest, and so does what needs it;
#   a lab on one load: today's settings and all of the new ones; all but one, as one that has to go would leave them; one at a time; today's again in between. Windows of 1.4
#   rows (a story), 4 (Rust), 7 and up to 12 (two writers of code), up to 16 (three), two windows on their way, a prompt of 128,000 tokens, alone and beside a short one, and a
#   temperature above 0. At the end every kernel's times in a window, traced, with all settings and with today's (BENCH/libtracer.so, where there is one).
# A run costs 10 seconds before its first token: an Engine of its own, and with it the drafter's 9 GB. ONLY=tests: the first part alone, exit 1 where a test failed; another lab
# can ask that before it turns the settings on. SKIP=NAME,NAME (or SKIP=none): the lab alone, without those settings; the tests were run before. HOLD: the seconds there are, the
# lab's last arms are cut off. The experts stay where the load put them: with the same bits every arm runs the same windows.
source /out/lib.sh
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"; echo "$CUDA_VISIBLE_DEVICES" > /out/cards.txt; n=${#C[@]} four=$(IFS=,; echo "${C[*]:0:4}") rest=$(IFS=,; echo "${C[*]:4}")
pre=FNX; pre+=_DS41_   # (hold.sh looks up every whole name it finds in here; the ones put together below are the sources' own)
settings="RING ROUTER16 SMALL_CODE MERGE SHARE SUM_HALVES SCORE_SHARE ENGRAM_SHARE ONE_FENCE"
declare -A needs=([SHARE]="RING MERGE ROUTER16" [SCORE_SHARE]="MERGE")   # (the engine refuses one without the ones it stands on)
off=" ${SKIP:-} "; off=${off//,/ }; off=${off/ none / }
t() { local n=$1 v=$2; shift 2; CUDA_VISIBLE_DEVICES=$v timeout 200 "$@" > "/out/$n.log" 2>&1; say "$n rc=$?"; }
passed() {   # LOG, or LOG:PART where a test has a verdict for each part
    [[ -z ${REHEARSAL:-} ]] || return 0
    local x; for x; do
        if [[ $x == *:* ]]; then grep -q "_test ${x#*:}: PASS" "/out/${x%:*}.log" || return 1
        else grep -qE "_test: (PASS|ok)|checks, 0 failed" "/out/$x.log" || return 1; fi
    done
}
if [[ -z ${SKIP:-} ]]; then
    # three chains, none waiting for another: the first stage's cards together, the others each alone and then together
    several() { t ring$1 "$2" bin/ds41_ring_test $3; t share$1 "$2" bin/ds41_share_test $3; t picks$1 "$2" bin/ds41_pick_share_test $3; }
    { t merge "$four" bin/ds41_merge_test   # merged kernels, a boundary with a loop, the shared Engram: the bits of what they stand for
      several 4 "$four" 4; } &
    { { t attn "${C[4]}" bin/ds41_attn_test; t dense "${C[4]}" bin/ds41_dense_test   # scores and picks by context; the projections, their sums by halves
        t order "${C[4]}" bin/ds41_kern_test order; } &   # requests, taken the moment their number shows
      { t kern "${C[5]}" bin/ds41_kern_test   # the router from 16-bit weights, and its short form
        t mxs "${C[5]}" bin/ds41_mxs_test     # the experts, their sums by halves
        t code "${C[5]}" bin/ds41_code_test; } &   # what a kernel costs for coming after others
      wait; several b "$rest" $((n - 4)); } &
    wait
    cat /out/{merge,ring4,ringb,share4,shareb,picks4,picksb}.log 2> /dev/null | grep -E " us|PASS|FAIL|error" | cut -c1-230 >> /out/summary.txt
    cat /out/{code,mxs,order,dense}.log 2> /dev/null | grep -E "  T=|side stream|by halves|failed|FAIL" | cut -c1-230 >> /out/summary.txt
    grep -h "rows seen" /out/attn.log >> /out/summary.txt; grep -h "  T=.*boundary\|failed" /out/kern.log | cut -c1-420 >> /out/summary.txt
    while read -r k logs; do passed $logs || { off+="$k "; say "$k failed its test: not in the lab"; }; done <<< "RING ring4 ringb
MERGE merge:layers attn
ENGRAM_SHARE merge:engram
ROUTER16 kern
SMALL_CODE merge:small kern
SUM_HALVES mxs dense
SHARE share4 shareb
SCORE_SHARE picks4 picksb
ONE_FENCE order"
    if [[ ${ONLY:-} == tests ]]; then [[ -z ${off// } ]]; exit; fi
fi
for k in "${!needs[@]}"; do for x in ${needs[$k]}; do [[ $off == *" $x "* && $off != *" $k "* ]] && { off+="$k "; say "$k needs $x: not in the lab"; }; done; done
all=; for k in $settings; do [[ $off == *" $k "* ]] || all+=" $k"; done
say "settings in the lab:$all"
fast_engine; fast_load
export FNX_DS41_ADAPT=0 FNX_BDECODE_IDS=1 FNX_DS41_PHASE_TIMING=1 FNX_DS41_CPU_TRACE_CALLS=4096 FNX_DS41_BUSY=1
arm() {   # these settings on, the others off
    local k v; echo "@${pre}WINDOW_FAST=2"   # (any set that can work: which ones an engine takes by itself is what this lab is to say)
    for k in $settings; do [[ " $* " == *" $k "* ]] && v=1 || v=0; [[ $k == RING ]] && v=$((v ? 3 : 1)); echo "@$pre$k=$v"; done
}
together() {   # all of them, as they are served where none is missing
    if [[ -n ${off// } ]]; then arm $all; else for k in $settings; do echo "@$pre$k="; done; echo "@${pre}WINDOW_FAST=1"; fi
}
has() { [[ " $all " == *" $1 "* ]]; }
one() { has $1 && echo "$(arm ${needs[$1]:-} $1) ${*:2}"; }   # on top of what it needs
but() {   # all but this one and what needs it
    has $1 || return
    local k set=; for k in $all; do [[ $k == "$1" || " ${needs[$k]:-} " == *" $1 "* ]] || set+=" $k"; done; echo "$(arm $set) ${*:2}"
}
# a lab with the cards' power beside it, five times a second (NAME.power), and when each of its lines came (NAME.times): kernels that wait take the time of kernels that
# compute, and few of their watts
watched() {
    local name=$1 n=0 l new p q; shift; : > /out/$name.log
    if command -v nvidia-smi > /dev/null; then nvidia-smi --query-gpu=timestamp,uuid,power.draw,utilization.gpu,clocks.sm --format=csv,noheader,nounits -lms 200 > /out/$name.power 2>&1 & p=$!; fi
    while :; do
        mapfile -s $n -t new < /out/$name.log; n=$((n + ${#new[@]}))
        for l in "${new[@]}"; do [[ $l == *overall* || $l == "lanes_decode set"* ]] && echo "$EPOCHREALTIME ${l:0:150}"; done
        sleep .1
    done > /out/$name.times & q=$!
    lab $name "$@"; sleep .3; kill $q $p 2> /dev/null
}
S="$H/h_story.bin" R="$H/h_rust.bin" P="$H/h_lru.bin,$H/h_rust.bin" L=/bench/long/l_128k.bin
G="@FNX_PIPE_GROUPS=2 $P @FNX_PIPE_GROUPS=1" Q="$S $R $P" three="$P,$H/h_rust.bin" mixed="$R,$L" warm="@FNX_BDECODE_TEMP=0.6 $P @FNX_BDECODE_TEMP=0"
scores() { echo "logits=ref/ds41_code2048.bin,ref/ds41_code2048-cont.lgr,11,/out/scores-$1.lgr"; }   # a given text in windows of 11: the 64 best scores of every position
rare="@FNX_DS41_RING_TAGS=64 $R @FNX_DS41_RING_TAGS= @FNX_DS41_GRAPH_LIMIT=0 $R @FNX_DS41_GRAPH_LIMIT="   # rings cleared on the way; no graphs
# (the texts' Engram rows come from the disk the first time: that run of a text is no reference)
runs="$(arm) $Q $G $L $(scores today) $warm $(together) $Q $G $L $(scores all) $warm $three $mixed $(arm) $three $mixed $Q"
for k in $settings; do runs+=" $(but $k $R $P)"; [[ $k == SCORE_SHARE ]] && has $k && runs+=" $L"; done
runs+=" $(together) $rare $Q $(arm) $Q"
for k in $settings; do runs+=" $(one $k $Q)"; done
runs+=" $(arm) $Q $G"
if [[ -e /bench/libtracer.so ]]; then   # it records while the gate is there: over the last four runs (what comes after it runs 0.4 to 0.9 ms a window longer)
    export CUDA_INJECTION64_PATH=/bench/libtracer.so CUPTI_TRACE_OUT=/out/trace CUPTI_TRACE_GATE=/out/trace.on
    before=$(tr ' ' '\n' <<< "$runs" | grep -vc '^@\|^$\|^logits='); echo "$before 4" > /out/traced.txt; runs+=" $(together) $S $P $(arm) $S $P"
    seen() { local x; until x=$(grep -c overall /out/window.log 2> /dev/null); (( ${x:-0} >= $1 )); do sleep .1; done; }
    (seen $before; touch /out/trace.on; seen $((before + 4)); rm -f /out/trace.on) &
fi
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144
LAB_LIMIT=$((${HOLD:-1680} - SECONDS - 40)) watched window 192 $runs
kill %% 2> /dev/null; gzip -1 /out/trace.*.csv 2> /dev/null
[[ -s /out/scores-all.lgr ]] && say "a given text's scores with all of them on: $(cmp -s /out/scores-today.lgr /out/scores-all.lgr && echo "today's, bit for bit" || echo "NOT today's")"
python3 serve/ds41/table.py /out window >> /out/summary.txt
grep busy /out/window.log | cut -c1-260 >> /out/summary.txt
python3 serve/ds41/same_tokens.py /out/window.log >> /out/summary.txt
