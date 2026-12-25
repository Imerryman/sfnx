#!/usr/bin/env bash
# lab_start_test.sh: bin/fnx_run's look at all runs of a lab before it loads a model (lab_starts): what it takes, and what it refuses in which words. No card and no model; a build for six or eight cards.
set -uo pipefail
cd "$(dirname "$0")/.."
n=0 bad=0 out=$(mktemp -d) P=ref/ds41_code2048.bin
profile_env=()
trap 'rm -r "$out"' EXIT
read -r cards _ < build/ncard || exit 1
case "$cards" in
    6) stages=0-3:0-27,4-5:27-40 profile=serve/sfnx-ds41.json ;;
    8) stages=0-3:0-20,4-7:20-40 profile=serve/sfnx-ds41-8card.json ;;
    *) echo "lab_start_test: needs a build for six or eight cards" >&2; exit 1 ;;
esac
export FNX_DS41_ENGRAM=none.gguf FNX_DSPARK=none.gguf FNX_DSPARK_DEVICE=4 FNX_BATCH_DRAFTS=block FNX_STAGES=$stages FNX_CPU_POOL=1 FNX_CPU_POOL_NODES=0,1 FNX_DS41_COLD=pool FNX_DS41_CPU_PACK8=1 \
    FNX_DS41_MX_SPLIT=1 FNX_DS41_COMPACT=1 FNX_DS41_SUM_FIRST=1 FNX_DS41_DENSE_FAST=1 FNX_DS41_ATTN_FAST=1 FNX_DS41_ATTN_MMA=1 FNX_DS41_ADAPT=1
if ldd bin/fnx_run | grep -q "libcuda.so.1 => not found"; then   # no driver here: the toolkit's stub, which nothing calls before a model is loaded
    ln -s "$(ls "${CUDA_HOME:-/usr/local/cuda}"/lib64/stubs/libcuda.so)" "$out/libcuda.so.1"; export LD_LIBRARY_PATH=$out
fi
says() {   # CODE WORDS RUN...
    local want=$1 words=$2 said rc; shift 2
    said=$(FNX_BDECODE_CHECK=1 timeout 60 env "${profile_env[@]}" bin/fnx_run none.gguf lanes_decode block 192 "$@" 2>&1); rc=$?
    n=$((n + 1))
    [[ $rc == "$want" && $said == *"$words"* ]] || { bad=$((bad + 1)); echo "FAILED: $*: exit code $rc, not $want, or not '$words': $said"; }
}
fine() { says 0 "every run could start" "$@"; }
fine $P "$P,$P" "$P>$P" @FNX_DS41_ADAPT=0 "logits=$P,last:680,0,$out/a.lgr" "bulk=$P" "parked=$P"
FNX_DS41_PHASE_TIMING=1 says 2 "$P: FNX_DS41_PHASE_TIMING=1 needs the DS41 CPU pool and FNX_DS41_CPU_TRACE_CALLS=1..4096" $P   # (the quality run of 2026-12-24 found this out behind its load)
FNX_DS41_PHASE_TIMING=1 FNX_DS41_CPU_TRACE_CALLS=4096 fine $P
FNX_DS41_CPU_TRACE_CALLS=4097 says 2 "what the load reads: FNX_DS41_CPU_TRACE_CALLS: 0..4096" $P
FNX_CPU_POOL=0 says 2 "what the load reads: FNX_DS41_COLD=pool needs FNX_CPU_POOL=1" $P
FNX_DS41_MX_SPLIT=0 says 2 "what the load reads: FNX_DS41_ADAPT=1 needs" $P
# a set of window settings that has never run together is a lab's, and one that lacks something is nobody's
says 2 "never run together" $P @FNX_DS41_RING=3 @FNX_DS41_SMALL_CODE=1 $P
fine $P @FNX_DS41_WINDOW_FAST=2 @FNX_DS41_RING=3 @FNX_DS41_SMALL_CODE=1 $P
says 2 "FNX_DS41_SHARE needs FNX_DS41_RING" @FNX_DS41_WINDOW_FAST=2 @FNX_DS41_SHARE=1 $P
says 2 "FNX_DS41_ASK_NARROW=1 needs FNX_DS41_SUM_FIRST=1" @FNX_DS41_WINDOW_FAST=2 @FNX_DS41_ASK_NARROW=1 @FNX_DS41_SUM_FIRST=0 $P
pre=FNX_DS41_; says 2 "${pre}MERG: no setting of this name" "@${pre}MERG=1" $P   # (in pieces: ds41_contract_test reads the sources for names like that)
fine @FNX_DS41_WINDOW_FAST=2 @FNX_DS41_SHARE=1 @FNX_DS41_SHARE= $P   # (only what stands when a run begins counts)
fine @FNX_DS41_RING=3 @FNX_DS41_SMALL_CODE=1 "bulk=$P"   # (that run says that it failed, and the lab goes on)
# a server gets the kernel settings together, and a lab can try one that has what it needs
says 2 "a server gets them so or not at all" $P @FNX_DS41_GRID_CARRY=1 $P
fine @FNX_DS41_WINDOW_FAST=2 @FNX_DS41_GRID_CARRY=1 $P
says 2 "FNX_DS41_GRID_CARRY=1 needs FNX_DS41_ATTN_FAST=1" @FNX_DS41_WINDOW_FAST=2 @FNX_DS41_GRID_CARRY=1 @FNX_DS41_ATTN_FAST=0 $P
python3 -c 'import json, sys; print(*(f"{k}={v}" for k, v in json.load(open(sys.argv[1]))["env"].items()), sep="\0", end="\0")' "$profile" > "$out/profile" || exit 1
mapfile -d '' -t profile_env < "$out/profile"
fine $P
if [[ $cards == 8 ]]; then
    says 2 "FNX_DS41_BULK_COPY, _SKIP, _AT_ONCE, _AGAINST or _QUICK is another one" $P @FNX_DS41_BULK_COPY=2 $P
fi
profile_env=()
# what an Engine asks of the pool
fine @FNX_DS41_ANSWER_SUM=1 $P
FNX_CPU_POOL_NODES=0 says 2 "FNX_DS41_ANSWER_SUM: 0 or 1, for a pool on two NUMA nodes" $P @FNX_DS41_ANSWER_SUM=1 $P
says 2 "FNX_DS41_WARM: 0 to 8" @FNX_DS41_WARM=9 $P
FNX_DS41_ADAPT=0 says 2 "$P: FNX_DS41_ADAPT=1: the Model was loaded without it" $P @FNX_DS41_ADAPT=1 $P
says 2 "FNX_DS41_ADAPT_RESET: 0 or 1" @FNX_DS41_ADAPT_RESET=2 $P
# the runs themselves
says 2 "ref/nowhere.bin: cannot open" $P nowhere
says 2 "a run of 1..16 prompts" ","
says 2 "the prompt has 2048 tokens" "logits=$P,last:2048,0,$out/a.lgr"
says 2 "$out/none.lgr: No such file" "logits=$P,$out/none.lgr,0,$out/a.lgr"
says 2 "$out/none/: No such file" "logits=$P,last:680,0,$out/none/a.lgr"
says 2 "logits=PROMPT.bin,CONT.lgr|last:N,T,OUT.lgr" "logits=$P,last:680,0"
says 2 "@FNX_NAME=VALUE, not '@DS41_ADAPT=1'" @DS41_ADAPT=1 $P
# prompts in line: a lane each, and the setting on
FNX_DS41_READ_LINE=2 fine "line=$P,$P"
fine @FNX_DS41_READ_LINE=1 "line=$P,$P" @FNX_DS41_READ_LINE= $P
says 2 "line=$P,$P: FNX_DS41_READ_LINE=1 or 2" "line=$P,$P"
FNX_DS41_READ_LINE=2 says 2 "ref/nowhere.bin: cannot open" "line=$P,nowhere"
FNX_DS41_READ_LINE=3 says 2 "FNX_DS41_READ_LINE: 0, 1 or 2" $P
for k in 1 2 3; do   # (a prompt file: the record "tokens", one-dimensional, k tokens as floats)
    { printf '\6\0\0\0tokens\1\0\0\0'"\\$k"'\0\0\0\0\0\0\0'; for ((i = 0; i < k; i++)); do printf '\0\0\200\77'; done; } > "$out/$k.bin"
done
for k in 1 2; do FNX_DS41_READ_LINE=2 says 2 "a prompt of $k tokens: 3 at least" "line=$P,$out/$k.bin"; done
FNX_DS41_READ_LINE=2 fine "line=$P,$out/3.bin"
fine "$out/1.bin"   # (enough for a run that is no line=)
# without the switch it goes on to the model, which is not there, and a line that could not work does not get that far
for run in "1 $P" "2 nowhere"; do
    said=$(timeout 60 bin/fnx_run none.gguf lanes_decode block 192 "${run#* }" 2>&1); rc=$?; n=$((n + 1))
    [[ $rc == "${run%% *}" && $said != *"every run could start"* ]] || { bad=$((bad + 1)); echo "FAILED: ${run#* } without the switch: exit code $rc: $said"; }
done
echo "lab_start_test: $n lines, $bad failed"
[[ $bad == 0 ]]
