# Old and new attention on the same forced text, one load; then judge.py. The text is a continuation file (.lgr) without logits:
# CONT=dir with NAME.lgr for ref/ds41_NAME.bin; bin/ds41_ref makes the CPU reference's (6-8 minutes a text, on the CPUs).
source /out/lib.sh
fast_engine; fast_load; unset FNX_DS41_ATTN_FAST
score() { for f in "${CONT:-/bench/force}"/*.lgr; do n=$(basename "$f" .lgr); echo "logits=ref/ds41_$n.bin,$f,5,/out/$n-$1.lgr"; done; }
lab logits 160 @FNX_DS41_ATTN_FAST=0 $(score old) @FNX_DS41_ATTN_FAST=1 $(score new)
