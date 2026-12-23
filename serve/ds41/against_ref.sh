# One file of the model against the CPU reference reading the same file: the engine's logits on forced texts, their prompts read in bulk and in windows, KL and
# first choices (judge.py). MODEL=... for another file than UD-Q4_K_XL. REF is a folder with NAME.lgr for ref/ds41_NAME.bin, made beforehand on the CPUs alone:
#   bin/ds41_ref $MODELS ref/ds41_NAME.bin NAME.lgr --teacher ref/ds41_NAME_maya.bin [--main DIR]
# 8 minutes, most of them the load.
source /out/lib.sh
fast_engine; fast_load
export FNX_DS41_ADAPT=0
: "${REF:=/bench/reference}"
score() { for f in "$REF"/*.lgr; do n=$(basename "$f" .lgr); echo "logits=ref/ds41_$n.bin,$f,5,/out/$n-$1.lgr"; done; }
LAB_LIMIT=${LAB_LIMIT:-600} lab logits 160 $(score bulk) @FNX_DS41_BULK_ROWS=0 $(score windows); rc=$?
[[ -n ${REHEARSAL:-} ]] && exit $rc   # (no logits to judge)
for f in "$REF"/*.lgr; do
    n=$(basename "$f" .lgr)
    python3 "$PREFIX/serve/ds41/judge.py" "$f" "/out/$n-bulk.lgr" "/out/$n-windows.lgr" > "/out/$n.txt" 2>&1 || rc=1
    head -3 "/out/$n.txt" | cut -c1-200 | tee -a /out/summary.txt
done
exit $rc
