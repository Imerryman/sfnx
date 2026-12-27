# What a starting placement is worth on the cards: one load with one start, under 10 minutes. It is read as the engine loads, so every start is a hold of its
# own; both orders are today, even, even, today:
#
#   for s in today even even today; do hold.sh placement-$s BUILD 600 placement8.sh START=$s FNX_STAGES=0-3:0-22,4-7:22-40 FNX_DSPARK_DEVICE=4; done
#
# (first_hour8.sh: held placement-$s BUILD 600 placement8.sh CUT START=$s), then anywhere: python3 serve/ds41/placement_table.py RUN...
# BENCH/placement holds the starts (START.bin, made by placement.py) and the texts (placement_texts.py: in none of them); placement.py and placement_table.py,
# which says what came out, lie in BENCH itself.
# Two streams in two groups write each pair of texts three times: with experts that stay, untimed, which also brings the texts' Engram rows into RAM; with
# experts that move, from the start; and in the other order, from wherever the texts before have left them. The CPU's requests are written down in all three:
# they are the cold experts a window, and tell whether the engine has started as the file says.
source /out/lib.sh
fast_engine; fast_load
P=/bench/placement START=${START:-today}
export FNX_EXPERT_ROUTES=$P/$START.bin FNX_DS41_DRAFT_FAST=2 FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1 FNX_DS41_BUSY=1 FNX_PIPE_GROUPS=2
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=${POOL:-786432}   # as it would serve, so that as many experts fit; six cards: POOL=393216
for x in ${MORE:-}; do export "${x?}"; done   # this run's own: MORE="FNX_DS41_ADAPT_BACKED=100"
[[ $(stat -c %s "$FNX_EXPERT_ROUTES") == 122880 ]] || { say "no start $FNX_EXPERT_ROUTES rc=2"; exit 2; }
say "start $START $(sha256sum < "$FNX_EXPERT_ROUTES" | cut -c1-16)"
pair() { echo "$P/n_$1.bin,$P/n_$2.bin"; }
A="$(pair think1 think2) $(pair prose1 prose2) $(pair code1 code2) $(pair call1 call2)" B="$(pair think3 think4) $(pair prose3 prose4) $(pair code3 code4)"
LAB_LIMIT=${LAB_LIMIT:-570} lab placement "${N:-160}" @FNX_DS41_ADAPT_RESET=1 @FNX_DS41_ADAPT=0 @FNX_DS41_REQUEST_LOG=/out/stay.txt $A $B @FNX_DS41_ADAPT=1 @FNX_DS41_REQUEST_LOG=/out/start.txt $A $B \
    @FNX_DS41_ADAPT_RESET=0 @FNX_DS41_REQUEST_LOG=/out/later.txt $B $A; rc=$?
python3 /bench/placement_table.py --one /out "$FNX_EXPERT_ROUTES" >> /out/summary.txt 2>&1 || rc=3
exit $rc
