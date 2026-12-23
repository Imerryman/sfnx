# Does a read that has streams of its own on the cards (FNX_DS41_BULK_TRACK) leave the writer beside it its speed and get through sooner than one that stands between its whole
# windows? One load, then about 6 minutes. With experts that stay, so that every arm reads and writes the same. A read of 191 tokens beside a writer of code, one of prose, and
# two of code. track_verdict.py says how much of it got done together, and one word. Last, and not in the word, a read of 13,584 tokens in the server's chunks beside two writers: its
# kernels are five times as long, and the writers are not to starve ("at most without one": the longest time without a window).
source "${OUT:-/out}/lib.sh"
fast_engine; fast_load
export FNX_DS41_DRAFT_FAST=2 FNX_DS41_FETCH=1 FNX_DS41_BUSY=1 FNX_DS41_ADAPT=0 FNX_DS41_BULK_ROWS=1024 FNX_DS41_BULK_CPU_US=141,65,22.5 FNX_DS41_BULK_QUICK=7
# (not FNX_DS41_BULK_TIMING: with it a read's thread waits at the end of a stage for its stream to be empty, which today is the windows' too)
export FNX_BDECODE_IDS=1 FNX_BDECODE_BITS=1 FNX_BDECODE_TEMP=0 FNX_BDECODE_EOS=0 FNX_BDECODE_SEED=42 FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=131072
# Not fewer: streams that share a hardware queue wait for each other. With the driver's own 8 a window's sum that waits for another card can stand before the read's work here, and
# the read's before that window's sum there: neither would end
export CUDA_DEVICE_MAX_CONNECTIONS=32
J=$H/h_js.bin V=$H/h_review.bin L=$H/h_lru.bin R=$H/h_rust.bin N=$BENCH/long/l_190.bin M=$BENCH/long/l_13584.bin
two="@FNX_PIPE_GROUPS=2 $L,$R" one="@FNX_PIPE_GROUPS=1"   # (two writers have a window each, as in the server)
side="$J>$N $V>$N $two>$N $one"
arm() { echo "@FNX_DS41_BULK_BESIDE=$1 @FNX_DS41_BULK_TRACK=$2 @FNX_DS41_BULK_COPY=$3"; }   # pieces of so many experts for the CPU; the track; copies of cold experts
# 1: a stream of its own; 3: and the windows' boundaries cut; 5: the windows' streams first; 7: both. What the word needs comes first and twice, and what can be spared last, so that a
# run that LAB_LIMIT ends has it. The served profile has pieces of eight
runs="$one $J $V $two $one $(arm 0 0 1) $N $side $(arm 8 0 1) $side $(arm 4 1 1) $N $side $(arm 4 0 1) $N $side $(arm 4 5 1) $side $(arm 8 0 1) $side $(arm 4 1 1) $side
    @FNX_DS41_BULK_SHARED=1024 $(arm 8 0 1) $two>$M $(arm 4 1 1) $two>$M $(arm 4 5 1) $two>$M $(arm 0 0 1) $two>$M $one @FNX_DS41_BULK_SHARED=
    $(arm 4 1 0) $side $(arm 4 0 0) $side $(arm 4 3 1) $side $(arm 4 7 1) $N $side $(arm 4 0 1) $side"
bad=0
# when each line of the log was there (the time of day, lines by then): what else the box did during an arm can be looked up
while sleep 1; do echo "$(date -u +%T) $(wc -l 2> /dev/null < "$OUT/track.log" || echo 0)"; done > "$OUT/track.times" & clock=$!
LAB_LIMIT=${LAB_LIMIT:-1000} lab track 200 $runs || bad=1
kill $clock 2> /dev/null
python3 serve/ds41/same_tokens.py "$OUT/track.log" 200 $runs > "$OUT/track.same" 2>&1 || bad=1
say "the same tokens and bits: $(tail -1 "$OUT/track.same")"; grep "NOT AS" "$OUT/track.same" | cut -c1-220 | head -12 >> "$OUT/summary.txt"
python3 serve/ds41/track_verdict.py "$OUT/track.log" l_190 > "$OUT/track.verdict" 2>&1 || bad=1
cat "$OUT/track.verdict" >> "$OUT/summary.txt"
grep "13584 tokens read" "$OUT/track.log" | cut -c1-260 >> "$OUT/summary.txt"
grep -h "a track of its own\|timed out" "$OUT"/track.{log,err} | sort | uniq -c | sort -rn | cut -c1-240 | head -8 >> "$OUT/summary.txt"
(( bad )) && say "track: NOT AS IT SHOULD BE, whatever the word above" || say "track: every stream and read as without it; the word above counts"
exit $bad
