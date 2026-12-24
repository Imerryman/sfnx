#!/bin/bash
# WP9c: the bounded cold backing (FNX_DS41_BACKING=ring, the default) against WP9b's two backings, by the prefix
# checker's per-layer residual dumps on two physical cards (pair3). Bit-identical dumps or a failure.
#
#   tools/ds41_backing_check.sh run OUT        inside a GPU window: five prefix runs, OUT-<arm>-l*-p*.bin, OUT-<arm>.log
#   tools/ds41_backing_check.sh compare OUT [WP9B_DUMPS]   anywhere (cmp, no CUDA); WP9B_DUMPS: WP9b's own prefix
#                                                          dumps (out/wp9b-gpu-prefix), compared with the sync arm
#
# Arms (ref/ds41_intervals.bin, 104 tokens, seven MAXT windows):
#   sync21     layers [0,21), WP9b's prefix backing: one window's slab refilled by host syncs
#   ring21     layers [0,21), the ring at its defaults (4096 MiB slab, 16 GiB page-cache budget)
#   ringmin21  layers [0,21), the smallest ring (a layer's 96 slices), a 1 GiB page-cache budget, 2 copy threads
#   full2      layers [0,2), WP9b's full pinned backing; 400 resident experts so 368 a card are cold and pinned
#              (the full [0,21) cold set, ~129 GB, does not fit pair3's 12 GiB cap)
#   ring2      layers [0,2), the same residency through the smallest ring
set -uo pipefail
mode=${1:?run or compare}; out=${2:?output prefix}
prompt=ref/ds41_intervals.bin
arms=(sync21 ring21 ringmin21 full2 ring2)
arm_hi() { case $1 in *21) echo 21;; *2) echo 2;; esac; }
arm_env() {
    case $1 in
        sync21) echo FNX_DS41_BACKING=sync;;
        ring21) echo FNX_DS41_BACKING=ring;;
        ringmin21) echo FNX_DS41_BACKING=ring FNX_DS41_SLAB_MIB=0 FNX_DS41_PAGECACHE_MIB=1024 FNX_DS41_STAGE_THREADS=2;;
        full2) echo FNX_DS41_BACKING=full FNX_DS41_RESIDENT_MAX=400;;
        ring2) echo FNX_DS41_BACKING=ring FNX_DS41_RESIDENT_MAX=400 FNX_DS41_SLAB_MIB=0;;
    esac
}
same() {   # same A B HI: every dump of A has a byte-identical dump of B
    local a=$1 b=$2 hi=$3 n=0 d=0 miss=0 first=""
    for f in "$a"-l*-p*.bin; do
        [ -e "$f" ] || { echo "$a: no dumps"; return 1; }
        local rest=${f#"$a"-l}
        local l=${rest%%-p*}
        [ "$l" -lt "$hi" ] || continue
        local g="$b-l$rest"; n=$((n + 1))
        if [ ! -e "$g" ]; then miss=$((miss + 1)); [ -n "$first" ] || first="$g missing"
        elif ! cmp -s "$f" "$g"; then d=$((d + 1)); [ -n "$first" ] || first="$f differs from $g"; fi
    done
    echo "$(basename "$a") vs $(basename "$b"), layers [0,$hi): $n dumps, $d differ, $miss missing${first:+ (first: $first)}"
    [ "$n" -gt 0 ] && [ "$d" -eq 0 ] && [ "$miss" -eq 0 ]
}
case $mode in
run)
    failed=0
    for arm in "${arms[@]}"; do
        t0=$(date +%s)
        env $(arm_env "$arm") timeout 600 bash tools/ds41_engine_check.sh range "$prompt" "$out-$arm" "$(arm_hi "$arm")" > "$out-$arm.log" 2>&1
        r=$?
        echo "== $arm ($(arm_env "$arm")): exit $r, $(( $(date +%s) - t0 )) s"
        grep -E "cold backing|ds41 budget|prefix card|prefix Vm|PASS|rror|refused" "$out-$arm.log" | head -24
        [ "$r" -eq 0 ] || failed=1
    done
    exit "$failed";;
compare)
    failed=0
    same "$out-sync21" "$out-ring21" 21 || failed=1
    same "$out-sync21" "$out-ringmin21" 21 || failed=1
    same "$out-full2" "$out-ring2" 2 || failed=1
    if [ -n "${3:-}" ]; then same "$out-sync21" "$3" 21 || failed=1; fi
    for arm in "${arms[@]}"; do echo "$arm: $(grep -h "prefix card" "$out-$arm.log" | tr '\n' ' ')"; done
    [ "$failed" -eq 0 ] && echo "ds41_backing_check: PASS (bit-identical residuals)" || echo "ds41_backing_check: FAIL"
    exit "$failed";;
*) echo "usage: $0 run|compare OUT [WP9B_DUMPS]" >&2; exit 2;;
esac
