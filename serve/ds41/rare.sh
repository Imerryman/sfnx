# What a server seldom meets. One load: a read that is stopped, parked and taken up again, and nothing but reading on done with such a lane; a lane
# parked and brought back; a prompt whose last chunk is short (FNX_DS41_BULK_SHARED=64); ring tags that come round every forty windows; cards with room for
# four window graphs, and for none. A second one with the drafter on a card that does not lead its stage. The lab ends with 3 when a comparison
# fails, and every stream has to write the same tokens in all arms. 20 minutes.
source /out/lib.sh
fast_engine; fast_load
export FNX_BDECODE_IDS=1 FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=65536 FNX_DS41_ADAPT=0 FNX_PIPE_GROUPS=2
h() { local r=""; for x in "$@"; do r="$r,$H/h_$x.bin"; done; echo "${r#,}"; }
R="$(h lru rust) $(h lru rust review)" L=/bench/long/l_13584.bin C=ref/ds41_code2048.bin
LAB_LIMIT=900 lab rare 120 @FNX_DS41_BULK_AGAINST=3 bulk=$L @FNX_DS41_BULK_AGAINST= parked=$L @FNX_DS41_BULK_SHARED=64 bulk=$C @FNX_DS41_BULK_SHARED= \
    $R @FNX_DS41_RING_TAGS=64 $R @FNX_DS41_RING_TAGS= @FNX_DS41_GRAPH_LIMIT=4 $R @FNX_DS41_GRAPH_LIMIT=0 $R
FNX_DSPARK_DEVICE=${OTHER:-1} LAB_LIMIT=500 lab parked 8 parked=$L
grep -h "FAILED\|parked and brought\|missing\|draft block" /out/rare.log /out/parked.log | cut -c1-200 >> /out/summary.txt
grep "ds41 graphs\|no room" /out/rare.err | cut -c1-200 >> /out/summary.txt; grep "overall" /out/rare.log | cut -c1-200 >> /out/summary.txt
python3 serve/ds41/same_tokens.py /out/rare.log | tee -a /out/summary.txt
