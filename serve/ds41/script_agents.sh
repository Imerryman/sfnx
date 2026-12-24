# Agents that play a script (script_bench.py): the same prompts and the same replies in every run, so that the plain clock compares builds. A lab build with fixed replies, SET=... with its switches: writing them down (WHAT=record) or taking them from
# the file (WHAT=play, SCRIPT=/bench/scripts/SET/script.json, LOAD=the load's number in the referee's manifest). PARTS: the phases to play, in the order four six two one. ARGS: more for the client (record: --set, --lengths real). 25 minutes with the load, a recording up to 35. It ends with what the client says.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # as it is served
export FNX_DS41_POOL_POSITIONS=${POOL:-1179648} CONV_CACHE_MIB=${CACHE:-6144} FNX_DS41_SERVER_PIPE=1 SERVE_LIMIT=1000
L=${LABEL:-script}
if [[ -n ${REHEARSAL:-} ]]; then steps=("1700:python3 /bench/script_bench.py record --label $L --lengths tiny" "1700:python3 /bench/script_bench.py play --label $L --script /out/script.json four six two one")
elif [[ ${WHAT:?record or play} == record ]]; then steps=("3000:python3 /bench/script_bench.py record --label $L ${ARGS:-}")
else steps=("3000:python3 /bench/script_bench.py play --label $L --load ${LOAD:?its number in the manifest} --script ${SCRIPT:?the recorded script} ${ARGS:-} ${PARTS:-four six two one}"); fi
echo "$CUDA_VISIBLE_DEVICES" > /out/cards.txt
python3 /bench/served_steps.py "$L" "${steps[@]}"; rc=$?
grep -hE "repl(y|ies) from the file|not in (it|the file)" "/out/$L.engine.log" 2>/dev/null | tail -2 >> /out/summary.txt
say "$L rc=$rc"
exit $rc
