# The routed experts in UD-Q2_K_XL's i-quants on one card (bin/ds41_iq_test): every pair's products against the host's sums, then their times
# beside MXFP4's, in turn, on the slices of six and eight cards. No model. About 3 minutes; the first card given is the one it takes.
source /out/lib.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}
t0=$SECONDS
timeout 300 bin/ds41_iq_test check > "$OUT/check.log" 2>&1; rc=$?
say "check rc=$rc $((SECONDS - t0)) s: $(tail -1 "$OUT/check.log")"
t0=$SECONDS
timeout 420 bin/ds41_iq_test time "${REPS:-40}" > "$OUT/time.log" 2>&1; rc=$?
say "time rc=$rc $((SECONDS - t0)) s: $(tail -1 "$OUT/time.log")"
