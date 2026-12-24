# Prompts read in bulk: how fast from 190 to 128,000 tokens and where the time goes, their logits against the windows', and what leaving rows
# out changes beside what other chunks change anyway. bench/long: long_prompts.py. 25 minutes.
source /out/lib.sh
fast_engine; fast_load
export FNX_MAX_CTX=131072 FNX_DS41_POOL_POSITIONS=131072 FNX_DS41_BULK_TIMING=1 FNX_DS41_ADAPT=0 FNX_DS41_ADAPT_RESET=1
B=/bench/long M=$B/l_13584.bin L="$B/l_190.bin ds41_code2048 $H/h_long_doc.bin"
score() { for n in code2048 code13600; do echo "logits=ref/ds41_$n.bin,ref/ds41_$n-cont.lgr,5,/out/$n-$1.lgr"; done; }
LAB_LIMIT=1400 lab reads 96 $L $M $L $M $(score bulk) @FNX_DS41_BULK_SKIP=0 $L $M @FNX_DS41_BULK_SKIP=1 $B/l_64k.bin $B/l_128k.bin \
    @FNX_DS41_BULK_COPY=2 @FNX_DS41_BULK_AGAINST=1 bulk=$M @FNX_DS41_BULK_AGAINST=2 bulk=$M @FNX_DS41_BULK_AGAINST=0 @FNX_DS41_BULK_COPY=1 \
    @FNX_DS41_BULK_ROWS=0 $L $(score windows)
grep "ds41 bulk:" /out/reads.err | cut -c1-200 >> /out/summary.txt
grep "against" /out/reads.log | cut -c1-200 >> /out/summary.txt
