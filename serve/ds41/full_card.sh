# Cards without room for graphs: one stream, two and three, as usual, then with room for four window graphs and with none. Every arm has to write the
# same tokens. The server's part of it is `served` with MORE_x="FNX_DS41_GRAPH_LIMIT=4". 8 minutes.
source /out/lib.sh
fast_engine; fast_load
export FNX_BDECODE_IDS=1 FNX_MAX_CTX=65536 FNX_DS41_POOL_POSITIONS=65536 FNX_DS41_ADAPT=0
h() { local r=""; for x in "$@"; do r="$r,$H/h_$x.bin"; done; echo "${r#,}"; }
R="ds41_edits $(h lru rust) $(h lru rust review)"
LAB_LIMIT=700 lab full 120 $R @FNX_DS41_GRAPH_LIMIT=4 $R @FNX_DS41_GRAPH_LIMIT=0 $R
grep "ds41 graphs\|no room" /out/full.err | cut -c1-200 >> /out/summary.txt; grep "overall" /out/full.log | cut -c1-200 >> /out/summary.txt
python3 serve/ds41/same_tokens.py /out/full.log | tee -a /out/summary.txt
