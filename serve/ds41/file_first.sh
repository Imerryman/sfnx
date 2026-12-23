# A file of the model for the first time on the cards, all on one load: the engine's logits on forced texts against the CPU reference's of the same file (as
# against_ref.sh has them), then the held-out texts as texts.sh has them, with experts that move and with experts that stay, and at the end up to 400 of the
# experts that ever moved, in VRAM and in RAM, byte for byte against the file. MODEL=... is the file, REF=... the folder that references.sh made from it.
# 12 minutes, 5 of them the load. When it fails, load_check.sh says whether the load is right by itself.
source /out/lib.sh
fast_engine; fast_load
export FNX_BDECODE_IDS=1 FNX_BDECODE_BITS=1 FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=393216 FNX_DS41_ADAPT_RESET=1 FNX_DS41_CPU_TRACE_CALLS=4096 FNX_DS41_BUSY=1
export FNX_DS41_ADAPT_CHECK=16
: "${REF:=/bench/reference}"
h() { local r=""; for x in "$@"; do r="$r,$H/h_$x.bin"; done; echo "${r#,}"; }
R="$(h lru) $(h rust) $(h story) $(h letter) $(h review) $(h lru rust) $(h story letter) $(h lru rust review csv) $(h long_doc)"
score() { for f in "$REF"/*.lgr; do n=$(basename "$f" .lgr); echo "logits=ref/ds41_$n.bin,$f,5,/out/$n-$1.lgr"; done; }
LAB_LIMIT=${LAB_LIMIT:-780} lab first 160 @FNX_DS41_ADAPT=0 $(score bulk) @FNX_DS41_BULK_ROWS=0 $(score windows) @FNX_DS41_BULK_ROWS=4096 \
    @FNX_DS41_ADAPT=1 $R @FNX_DS41_ADAPT=0 $R @FNX_DS41_ADAPT=1 @FNX_DS41_ADAPT_CHECK=400 "$(h lru)"; rc=$?
grep "overall\|ds41 adapt" /out/first.log | cut -c1-260 >> /out/summary.txt
[[ -n ${REHEARSAL:-} ]] && exit $rc   # (no logits to judge)
for f in "$REF"/*.lgr; do
    n=$(basename "$f" .lgr)
    python3 "$PREFIX/serve/ds41/judge.py" "$f" "/out/$n-bulk.lgr" "/out/$n-windows.lgr" > "/out/$n.txt" 2>&1 || rc=1
    head -3 "/out/$n.txt" | cut -c1-200 | tee -a /out/summary.txt
done
exit $rc
