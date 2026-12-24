# What a server seldom meets. One load: a read that is stopped, parked and taken up again, and nothing but reading on done with such a lane; a lane
# parked and brought back; a prompt whose last chunk is short (FNX_DS41_BULK_SHARED=64); ring tags that begin again during a run; cards with room for
# four window graphs, and for none, where one finds that out after others have theirs; requests at a temperature on cards with the least room a server starts
# with. A second one with the drafter on a card that does not lead its stage, and with the stages left to the loader, as serve/sfnx-ds41.json leaves them.
# 20 minutes.
# Ends with 0 when the lab did, every run is in its log with all its tokens, they are the same in all arms, and each arm did what it is for (same_tokens.py);
# test_rare.py feeds it logs of which that is not so.
source "${OUT:-/out}/lib.sh"
fast_engine; fast_load
export FNX_BDECODE_IDS=1 FNX_BDECODE_TEMP=0 FNX_BDECODE_EOS=0 FNX_BDECODE_SEED=42 FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=65536 FNX_DS41_ADAPT=0 FNX_PIPE_GROUPS=2
bad=0
h() { local r=""; for x in "$@"; do r="$r,$H/h_$x.bin"; done; echo "${r#,}"; }
two=$(h lru rust) three=$(h lru rust review) L=$BENCH/long/l_13584.bin C=ref/ds41_code2048.bin
arms=(@FNX_DS41_BULK_AGAINST=3 "bulk=$L" @FNX_DS41_BULK_AGAINST= "parked=$L" @FNX_DS41_BULK_SHARED=64 "bulk=$C" @FNX_DS41_BULK_SHARED=
    "$two" "$three" @FNX_DS41_RING_TAGS=64 "$two" "$three" @FNX_DS41_RING_TAGS=
    @FNX_DS41_GRAPH_LIMIT=4 "$two" "$three" @FNX_DS41_GRAPH_LIMIT=0 "$two" "$three" @FNX_DS41_GRAPH_LIMIT=
    @FNX_BDECODE_TEMP=0.6 "$two" @FNX_BDECODE_LEAVE_MIB=16 "$two")
checked() {   # checked NAME N RUN...: the lab, then its log against what it was asked for
    lab "$@" || bad=1
    python3 serve/ds41/same_tokens.py "$OUT/$1.log" "${@:2}" > "$OUT/$1.same" 2>&1 || bad=1
    sed "s/^/$1: /" "$OUT/$1.same" >> "$OUT/summary.txt"
}
LAB_LIMIT=900 checked rare 160 "${arms[@]}"
unset FNX_STAGES
FNX_DSPARK_DEVICE=${OTHER:-1} LAB_LIMIT=500 checked parked 8 "parked=$L"
grep -h "parked and brought\|graphs refused\|cards are full\|overall" "$OUT/rare.log" "$OUT/parked.log" | cut -c1-220 >> "$OUT/summary.txt"
grep "ds41 graphs" "$OUT/rare.err" | cut -c1-200 >> "$OUT/summary.txt"
(( bad )) && say "rare: NOT AS IT SHOULD BE" || say "rare: all as it should be"
exit $bad
