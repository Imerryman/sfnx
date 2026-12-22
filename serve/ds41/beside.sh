# A short read that comes while somebody writes: the writer alone, the read alone, then the read beside the writer, with other streams' windows between the
# read's layers (FNX_DS41_BULK_BESIDE=8) and without, turn about, at four places of the writer's text. From the model: the writer keeps about 70% of
# its speed and the read takes 1.6 times as long. 9 minutes with the load.
source /out/lib.sh
fast_engine; fast_load
unset FNX_CPU_POOL_MIX   # not proven yet
export FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=65536 FNX_DS41_ADAPT_RESET=1 FNX_DS41_BULK_TIMING=1 FNX_DS41_BUSY=1
W=$H/h_lru.bin R=/bench/long/l_190.bin X=$H/h_rust.bin runs=()
for late in 40 70 100 130; do runs+=("@FNX_BDECODE_LATE=$late" @FNX_DS41_BULK_BESIDE=0 "$W>$R" @FNX_DS41_BULK_BESIDE=8 "$W>$R" "$X>$R" @FNX_DS41_BULK_BESIDE=0 "$X>$R"); done
LAB_LIMIT=800 lab beside 240 "$W" "$X" "$R" "${runs[@]}" "$W" "$X" "$R"
grep -h "lanes_decode set\|tokens read in\|overall\|busy" /out/beside.log | cut -c1-260 >> /out/summary.txt
