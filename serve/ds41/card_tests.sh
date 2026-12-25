# Every test program that needs a card, each on cards of its own: CI has none and can only compile them. To be run before a merge into main, once for each model's
# build that the change reaches. DeepSeek's on eight cards take about 5 minutes (the sums between cards 92 s and what the cards do together 91 s, one behind the other); no model but the drafter's is loaded (from DS41_MODELS, or else /mnt/qwen-test/maya-models-2026-12-15).
#
#   make -j18 ARCH=70 FNX_MODEL=ds41 FNX_NCARD=8 card-tests        # or fnx, nano, 27b, 35b, each with its own card count
#   serve/ds41/hold.sh cards BUILD 900 BUILD/serve/ds41/card_tests.sh
#
# A program that is not in bin/ is left out and named. Exit 1 if one fails, or if there was none at all. The last line of each says what it checked: /out/NAME.log.
source /out/lib.sh
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"; n=${#C[@]}
missing=() names=() k=0 h=0
t() {   # NAME CARDS PROGRAM [ARG...], in the background
    local name=$1 on=$2 t0=$SECONDS rc=0; shift 2
    CUDA_VISIBLE_DEVICES=$on timeout -k 10 300 "$@" > "/out/$name.log" 2>&1 || rc=$?
    echo "$rc" > "/out/$name.rc"; say "$name rc=$rc $((SECONDS - t0)) s: $(tail -n 1 "/out/$name.log" | cut -c1-150)"
}
has() { [[ -x $2 ]] && names+=("$1") || { missing+=("${2#bin/}"); return 1; }; }
one() { has "$1" "$2" || return 0; t "$1" "${C[k % n]}" "${@:2}" & k=$((k + 1)); (( k % n )) || wait; }   # the next card
stage() { has "$1" "$2" && (( n >= 4 )) || return 0; t "$1" "$(IFS=,; echo "${C[*]:$((h % 2 && n >= 8 ? 4 : 0)):4}")" "${@:2}" & h=$((h + 1)); (( n >= 8 && h % 2 )) || wait; }   # a stage's four cards, one socket: the first four, the other four
some() { local on; has "$1" "$3" && (( $2 <= n )) || return 0; on=$(IFS=,; echo "${C[*]:0:$2}"); t "$1" "$on" "${@:3}"; }   # the first so many, alone

one dense bin/ds41_dense_test          # fused projections: the bits of today's, and both speeds
one mxs bin/ds41_mxs_test              # experts in two planes: the same
one attn bin/ds41_attn_test            # attention and the indexer, old and new, against dense oracles
one kern bin/ds41_kern_test            # the first kernels against the CPU reference
one bulk bin/ds41_bulk_test            # a long read's kernels against sums in double precision
one top bin/ds41_top_test              # the picks out of a block, with ties
one bounds bin/ds41_pool_bounds_test   # calls to the CPU pool that have to be refused
one graph bin/ds41_admission_graph_test
one moves bin/ds41_migration_gpu_test  # an expert that moves, bit for bit
one keys bin/ds41_tries_attn_test      # tiles by key, grids that are carried on, a query made once: every byte of the kernels they stand in for
one short bin/ds41_tries_bulk_test     # short jobs of a long read's experts: the same
one topk bin/topk_test                 # the sampler's candidates against the CPU's
one kvpage bin/kv_page_test
one nanotop bin/nano_top_test
one tier bin/tier_kern_test            # the CPU tier's kernels through a mailbox
wait
if (( n >= 4 )) && has ring-a bin/ds41_ring_test; then   # each way of summing: the same bits on every card. A stage is a socket, so four and four
    t ring-a "$(IFS=,; echo "${C[*]:0:4}")" bin/ds41_ring_test 4 &
    if (( n == 6 || n == 8 )); then names+=(ring-b); t ring-b "$(IFS=,; echo "${C[*]:4}")" bin/ds41_ring_test $((n - 4)) & fi
    wait
fi
stage merge bin/ds41_merge_test        # what stands between a layer's projections, and an Engram layer's own, by merged kernels
stage answer bin/ds41_answer_test      # the CPU pool's answer in two parts and in one
stage inring bin/ds41_answer_ring_test # ... and each card's quarter of it in the cards' sum, against the two launches that this stands for
stage count bin/ds41_card_count_test   # a window's kept words as the last stage counts them, against the host's; the drafter's rings put aside and back
stage halves bin/ds41_dspark_test --cards 0,1,2,3   # the drafter's head and chain over a stage, whole and in two halves with more queued behind them, against one card's
stage behind bin/ds41_dspark_test --cards 0,1,2,3 --models "$MODELS" --replay -   # with its weights (MODELS is hold.sh's): drafts that begin behind a window, in every way that the drafter has, against the same drafts asked for by the host
stage picks bin/ds41_pick_share_test 4 # scores and picks by a stage's cards together
stage share bin/ds41_share_test 4 fence   # a layer's boundaries, router and sums by the cards together, and one of them asking the CPU
wait
if (( n >= 5 )) && has draft bin/ds41_dspark_test; then t draft "${C[0]},${C[4]}" bin/ds41_dspark_test --placement 0 1; fi   # the drafter on another card than the head
# ... and with its real weights, 9.4 GB of them (without --no-model): among the rest a draft recorded for some lanes and replayed for others, each with its own words. Without the
# model's files it fails, and is not left out.
if has weights bin/ds41_dspark_test; then t weights "${C[0]}" bin/ds41_dspark_test; fi
cards=${NCARD:-$((n < 4 ? n : 4))}     # of the build: these want exactly so many
some qsa 1 bin/qsa_split_test
some sums "$cards" bin/sum_direct_test
some rings "$cards" bin/s27_ring_test
some pipe 2 bin/pipe_gpu_test          # windows from stage to stage
some pipe2 2 bin/pipe2_gpu_test        # ... and from process to process
bad=(); for x in "${names[@]}"; do [[ -s /out/$x.rc && $(< "/out/$x.rc") == 0 ]] || bad+=("$x"); done
(( ${#missing[@]} )) && say "not in this build: ${missing[*]}"
say "card tests: ${#names[@]} run, ${#bad[@]} failed${bad:+: ${bad[*]}}"
(( ${#names[@]} && ! ${#bad[@]} ))
