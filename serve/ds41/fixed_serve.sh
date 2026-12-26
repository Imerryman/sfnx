# The engine's half of a run with fixed replies (first_hour8.sh script): it serves until the referee's client, which plays from a container of its own (fixed_side.sh), is through. Nothing of the script, of which turns count or of the other set is in here.
# What it leaves for the scoring: cards.txt, model.txt (files, sizes, times), and of the engine as it runs ran.txt (its program and that one's checksum), ran.env and ran.args; served_steps.py's config beside them.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # as it is served
export FNX_DS41_POOL_POSITIONS=${POOL:-1179648} CONV_CACHE_MIB=${CACHE:-6144} FNX_DS41_SERVER_PIPE=1 SERVE_LIMIT=1000
L=${LABEL:-script}
echo "$CUDA_VISIBLE_DEVICES" > /out/cards.txt
for f in "${MODEL%-00001-of-*}"-*.gguf ${FNX_DSPARK:-} ${FNX_DS41_ENGRAM//,/ } ${FNX_EXPERT_ROUTES:-}; do [[ -e $f ]] && stat -L -c '%n %s %Y' "$f"; done | sort -u > /out/model.txt
# (a rehearsal's stand-in runs in python: its program is the script)
ran='for p in /proc/[0-9]*; do f=$p/exe; x=$(readlink $f 2>/dev/null); [[ $x == */python* ]] && { x=$(tr "\0" "\n" < $p/cmdline 2>/dev/null | sed -n 2p); f=$x; }
case $x in */bin/sfnx) echo "$(sha256sum < "$f" | cut -c1-64) $x"; tr "\0" "\n" < $p/environ | LC_ALL=C sort > /out/ran.env; tr "\0" " " < $p/cmdline > /out/ran.args;; esac; done > /out/ran.txt; cat /out/ran.txt; [[ $(wc -l < /out/ran.txt) == 1 ]]'
if [[ -n ${REHEARSAL:-} ]]; then C=$BENCH/client; steps=("60:$ran" "1700:python3 $C/script_bench.py record --label $L --lengths tiny" "1700:python3 $C/script_bench.py play --label $L --load rehearsal --script /out/script.json four six two one")   # (both halves in one container there)
else steps=("60:$ran" "3300:until [ -e /out/side.done ]; do sleep 1; done; exit \$(cat /out/client.rc)"); fi
python3 /bench/served_steps.py "$L" "${steps[@]}"; rc=$?
grep -hE "repl(y|ies) from the file: .*requests|replies written: " "/out/$L.engine.log" 2>/dev/null | tail -2 >> /out/summary.txt
say "$L rc=$rc"
exit $rc
