# What one setting does to a conversation's reads, off / on / on / off on one load: 118,000 tokens in chunks of 4,096 rows and then twelve short reads of 48 to 1,100, twice each, in every one of the four from the same
# state with the same experts (hold.sh ... VARY=FNX_DS41_TILE_BY_KEY FNX_STAGES=0-3:0-20,4-7:20-40 FNX_DSPARK_DEVICE=4). For a setting an Engine takes when it is made and that short_reads.sh cannot name as an arm (those begin
# with FNX_DS41_BULK_). "turns FILE: N tokens read in S s" is the long read, "turns K: ROWS rows at HELD, ms: a a" the short ones; vary_reads.py holds them against each other. 10 minutes with the load.
# VARY="FNX_A FNX_B FNX_B+FNX_C": several, each against none (and FNX_B+FNX_C against FNX_B, too): none / A / B / B+C / B+C / B / A / none. ON=2: the value that means on, if not 1 (FNX_CPU_POOL_MIX is 0 or 2).
# A setting's own values, on and off, here and in WRITE: FNX_DS41_ADAPT_LEAD=5:1 (off is 0 when it isn't named).
# WRITE="FNX_A FNX_B": then, on the same load, the same four with these set together while one, two and three streams write held texts, greedy, with experts that stay: the text has to be the same token for token, and a window's
# time tells what the settings bring. 3 minutes more. VARY= may be left out then.
source /out/lib.sh
fast_engine; fast_load
unset FNX_CPU_POOL_MIX   # as it is served
V=${VARY:-} W=${WRITE:-} O=${ON:-1}; [[ -n ${REHEARSAL:-} ]] && V="FNX_DS41_BULK_SKIP FNX_DS41_BULK_QUICK=5:7 FNX_DS41_BULK_QUICK=5:7+FNX_DS41_BULK_COPY" W="FNX_DS41_SUM_FIRST FNX_DS41_ADAPT_LEAD=5:1"
[[ "$V$W" == FNX_* ]] || { say "VARY=FNX_.. or WRITE=FNX_..: which setting? rc=2"; exit 2; }
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_ADAPT_RESET=1 FNX_DS41_BULK_AT_ONCE=1 FNX_DS41_BULK_COPY=1 FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_CPU_US=141,65,22.5,512 FNX_DS41_BULK_BESIDE=8 FNX_DS41_BULK_BESIDE_FROM=256 FNX_DS41_BULK_TIMING=0 FNX_TURNS_FORCED=8
for x in ${SET:-}; do export "${x?}"; done
{ echo "0 118000"; at=118032; for n in 48 96 128 190 240 512 540 640 768 960 1024 1100; do echo "$at $((at + n))"; at=$((at + n + 32)); done; } > /out/vary.cuts
R=turns=/bench/turns/a.bin,/out/vary.cuts,2,- runs=()
declare -A yes=() no=(); plain() { local x n v r=""; for x in ${1//+/ + }; do n=${x%%=*} v=$O; [[ $x == *=* ]] && v=${x#*=}; [[ $x == + ]] || { yes[$n]=${v%%:*} no[$n]=0; [[ $v == *:* ]] && no[$n]=${v#*:}; }; r+=" $n"; done; r=${r// + /+}; echo "${r# }" > /tmp/plain; }
plain "$V"; V=$(< /tmp/plain); plain "$W"; W=$(< /tmp/plain)   # (from here on without their values; yes and no have them)
told() { local x r=""; for x in ${1//+/ }; do r+=",$x=${yes[$x]}"; done; echo "${r#,}"; }   # what means on, for vary_reads.py
read -ra all <<< "$V"; mapfile -t names < <(tr ' +' '\n\n' <<< "$V" | awk 'NF && !s[$0]++')
if (( ${#all[@]} )); then
    runs=(@FNX_TURNS_TABLE=/out/vary.txt); for x in "${names[@]}"; do runs+=("@$x=${no[$x]}"); done; runs+=("$R")   # (one ahead that doesn't count: the first run behind a load is 1 to 2% slower)
    back=(); for x in "${all[@]}"; do back=("$x" "${back[@]}"); done
    for on in none "${all[@]}" "${back[@]}" none; do
        for x in "${names[@]}"; do if [[ +$on+ == *"+$x+"* ]]; then runs+=("@$x=${yes[$x]}"); else runs+=("@$x=${no[$x]}"); fi; done
        runs+=("$R")
    done
    for x in "${names[@]}"; do runs+=("@$x=${no[$x]}"); done
fi
if [[ -n $W ]]; then
    h() { local r=""; for x; do r="$r,$H/h_$x.bin"; done; echo "${r#,}"; }
    runs+=(@FNX_BDECODE_IDS=1 @FNX_DS41_ADAPT=0 @FNX_PIPE_GROUPS=1 $(h review) $(h lru rust review))   # (the last two don't count)
    for on in 0 1 1 0; do
        for x in $W; do if (( on )); then runs+=("@$x=${yes[$x]}"); else runs+=("@$x=${no[$x]}"); fi; done
        runs+=(@FNX_PIPE_GROUPS=1 $(h review) $(h rust) $(h lru rust) $(h lru rust review) @FNX_PIPE_GROUPS=2 $(h lru rust) $(h review plan))
    done
fi
LAB_LIMIT=${LAB_LIMIT:-1050} lab vary 192 "${runs[@]}"; rc=$?
[[ -n ${REHEARSAL:-} ]] && { V=''; grep -c "^lanes_decode ids" /out/vary.log >> /out/summary.txt; }
python3 /bench/vary_reads.py /out/vary.log ${V:+--read "${V// /,}"} ${W:+--write "${W%% *}"} --on "$(told "$V $W")" >> /out/summary.txt; r2=$?
(( rc == 0 && r2 == 0 ))
