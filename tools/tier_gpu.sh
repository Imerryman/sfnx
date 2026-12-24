#!/bin/bash
# tools/tier_gpu.sh MODEL.gguf [RAM_GIB] - Nano's CPU expert tier (ds41 WP6, FNX_CPU_POOL=1) on the cards, every check in
# one call (a test window's). Needs bin/fnx_run and bin/tier_test built for the card count (make FNX_MODEL=nano
# FNX_NCARD=n bin/fnx_run bin/tier_test). RAM_GIB (default 24) is FNX_EXPERT_RAM_GIB: what the cards leave to the arena.
# Logs and logits in out/tier-gpu/. The checks:
#   1. teacher-forced logits, 64 steps after a 1024-token prompt (nano_long6k's, read through windows as the tier reads
#      prompts): the tier placed by the profile (A: the hot experts in VRAM) and by its inversion (B: the hottest experts
#      on the CPU, nearly every pick the pool's), A against B within Nano's bar (the code edit's KL 3.31e-3, top-1 95%):
#      the CPU's int8 math against the cards' on the experts that matter most, and every row's part in its place;
#      windows of 16 against windows of 5 (A16, A5);
#      TIER_REF=1: also every expert in VRAM (R, when the cards hold them all: four cards) against A and B, Nano's bar
#   2. lanes_greedy: 6 lanes of nano_edit1 rotated, 24 tokens each: batched windows give each lane's tokens as alone
#   3. decode: windows of 1 and of 6 rows (fnx_run rows over nano_long6k's tokens); each run's tier line gives the hit
#      rate, the calls to the pool and the CPU-exposed ms a window by block
# Exit 1 when a check fails, 2 when it cannot start.
set -u
M=${1:?usage: tools/tier_gpu.sh MODEL.gguf [RAM_GIB]}
G=${2:-24}
cd "$(dirname "$0")/.." || exit 2
O=out/tier-gpu
mkdir -p "$O"
[ -f "$M" ] || { echo "tier_gpu: no model at $M (is its directory mounted here?)"; exit 2; }
[ -x bin/fnx_run ] && [ -x bin/tier_test ] || { echo "tier_gpu: build bin/fnx_run and bin/tier_test first"; exit 2; }
bin/tier_test cut ref/nano_long6k.bin 1024 64 "$O/p1024.bin" "$O/c64.lgr" || exit 2
bin/tier_test invert data/expert-routes-nano.bin "$O/routes-inverted.bin" || exit 2
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2> /dev/null
echo "tier_gpu: $(nproc) CPUs, memory limit $(cat /sys/fs/cgroup/memory.max 2> /dev/null), memlock $(ulimit -l), FNX_EXPERT_RAM_GIB=$G"
export FNX_MAX_CTX=${FNX_MAX_CTX:-4096} FNX_KV_RESERVE_MIB=${FNX_KV_RESERVE_MIB:-512}
TIER=(env FNX_CPU_POOL=1 FNX_EXPERT_RAM_GIB="$G")
fail=0
run() {   # NAME CMD...: the command's output in $O/NAME.log; its status and the lines that matter
    local name=$1
    shift
    local t0
    t0=$(date +%s)
    timeout 1500 "$@" > "$O/$name.log" 2>&1
    local rc=$?
    echo "== $name: rc $rc in $(($(date +%s) - t0)) s"
    grep -E "cpu tier|lane [0-9]+:|logits:|windows of|K/V pages|calibration|error|failed|what\(\)|refused|not answer" "$O/$name.log" | tail -12 | cut -c1-900
    return $rc
}
run logits-a "${TIER[@]}" bin/fnx_run "$M" logits "$O/p1024.bin" "$O/c64.lgr" 5 "$O/a5.lgr" || fail=1
run logits-b "${TIER[@]}" FNX_EXPERT_PROFILE="$O/routes-inverted.bin" bin/fnx_run "$M" logits "$O/p1024.bin" "$O/c64.lgr" 5 "$O/b5.lgr" || fail=1
run logits-a16 "${TIER[@]}" bin/fnx_run "$M" logits "$O/p1024.bin" "$O/c64.lgr" 16 "$O/a16.lgr" || fail=1
echo "== A (hot experts in VRAM) against B (the hottest on the CPU), Nano's bar:"
bin/tier_test lgrcmp "$O/a5.lgr" "$O/b5.lgr" 3.31e-3 95 || fail=1
if cmp -s "$O/a5.lgr" "$O/a16.lgr"; then
    echo "== windows of 16 rows: the 5-row windows' logits byte for byte"
else
    echo "== windows of 16 rows against windows of 5 (not byte for byte):"
    bin/tier_test lgrcmp "$O/a5.lgr" "$O/a16.lgr"
fi
if [ "${TIER_REF:-0}" = 1 ]; then
    run logits-ref bin/fnx_run "$M" logits "$O/p1024.bin" "$O/c64.lgr" 5 "$O/r5.lgr" || fail=1
    echo "== every expert in VRAM (R) against A, then B, Nano's bar:"
    bin/tier_test lgrcmp "$O/r5.lgr" "$O/a5.lgr" 3.31e-3 95 || fail=1
    bin/tier_test lgrcmp "$O/r5.lgr" "$O/b5.lgr" 3.31e-3 95 || fail=1
fi
run lanes "${TIER[@]}" FNX_LANES=12 bin/fnx_run "$M" lanes_greedy ref/nano_edit1.bin 6 24 || fail=1
run rows1 "${TIER[@]}" bin/fnx_run "$M" rows ref/nano_long6k.bin 1 400 || fail=1
run rows6 "${TIER[@]}" bin/fnx_run "$M" rows ref/nano_long6k.bin 6 200 || fail=1
echo "tier_gpu: $([ $fail = 0 ] && echo all passed || echo FAILED)"
exit $fail
