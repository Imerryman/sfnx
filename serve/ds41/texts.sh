# The held-out texts on one load, one, two and four streams at temperature 0: with experts that move, as served, then with experts that stay, and what every
# read left of its prompt to the last bit. For two builds that are to do the same (before_after.py holds one's log against the other's), or for two files of
# the model (MODEL=...: other tokens, but the same work). 7 minutes, most of them the load. SERVED=1: with the settings that are served, for a comparison of speed.
source /out/lib.sh
fast_engine; fast_load
export FNX_BDECODE_IDS=1 FNX_BDECODE_BITS=1 FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=393216 FNX_DS41_ADAPT_RESET=1 FNX_DS41_CPU_TRACE_CALLS=4096 FNX_DS41_BUSY=1
export FNX_DS41_ADAPT_CHECK=16   # behind every run so many of the experts that ever moved, in VRAM and in RAM, against the file
served
h() { local r=""; for x in "$@"; do r="$r,$H/h_$x.bin"; done; echo "${r#,}"; }
R="$(h lru) $(h rust) $(h story) $(h letter) $(h review) $(h lru rust) $(h story letter) $(h lru rust review csv) $(h long_doc)"
LAB_LIMIT=${LAB_LIMIT:-540} lab texts 160 @FNX_DS41_ADAPT=1 $R @FNX_DS41_ADAPT=0 $R; rc=$?
grep "overall\|ds41 adapt" /out/texts.log | cut -c1-260 >> /out/summary.txt
exit $rc
