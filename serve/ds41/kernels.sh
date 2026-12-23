# The rewritten kernels against the ones they replace: no model, each test on cards of its own. 2 minutes.
source /out/lib.sh
IFS=, read -ra C <<< "$CUDA_VISIBLE_DEVICES"
t() { local n=$1 v=$2; shift 2; CUDA_VISIBLE_DEVICES=$v timeout 300 "$@" > "/out/$n.log" 2>&1; say "$n rc=$?"; }
t dense "${C[0]}" bin/ds41_dense_test &   # fused projections: the bits of today's, and both speeds
t mxs "${C[1]}" bin/ds41_mxs_test &       # experts in two planes: the same
t attn "${C[2]}" bin/ds41_attn_test &     # attention and the indexer, old and new, against dense oracles
t kern "${C[3]}" bin/ds41_kern_test &
wait
n=${#C[@]}
t ring4 "$(IFS=,; echo "${C[*]:0:4}")" bin/ds41_ring_test 4 &   # each way of summing: the same bits on every card
t ringb "$(IFS=,; echo "${C[*]:4}")" bin/ds41_ring_test $((n - 4)) &
wait
