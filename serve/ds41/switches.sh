# Each setting alone on one load, then all of them, the old stack first, in the middle and last. 15 minutes.
source /out/lib.sh
export FNX_DS41_LOAD_THREADS=24 FNX_BDECODE_IDS=1 FNX_DS41_CPU_TRACE_CALLS=4096 FNX_DS41_PHASE_TIMING=1
off="@FNX_DS41_RING=0 @FNX_DS41_ATTN_FAST=0 @FNX_DS41_DENSE_FAST=0 @FNX_DS41_DRAFT_FAST=0 @FNX_DS41_SUM_FIRST=0 @FNX_DS41_WARM=0"
LAB_LIMIT=700 lab old 160 $P3 ds41_code2048 @FNX_DS41_RING=1 $P3 $off @FNX_DS41_ATTN_FAST=1 $P3 $off @FNX_DS41_DENSE_FAST=1 $P3 $off $P3 \
    @FNX_DS41_DRAFT_FAST=1 $P3 $off @FNX_DS41_SUM_FIRST=1 $P3 $off @FNX_DS41_WARM=3 $P3 \
    @FNX_DS41_RING=1 @FNX_DS41_ATTN_FAST=1 @FNX_DS41_DENSE_FAST=1 @FNX_DS41_DRAFT_FAST=1 @FNX_DS41_SUM_FIRST=1 $P3 ds41_code2048 $off $P3 ds41_code2048
# what a load reads: the experts' planes and the compact plan
fast_engine; fast_load
LAB_LIMIT=600 lab new 160 $P3 ds41_code2048 $H/h_*.bin $P3 ds41_code2048 $H/h_*.bin
