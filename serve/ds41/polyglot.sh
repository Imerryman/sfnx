# A served engine for Aider's Polyglot benchmark, which polyglot_side.sh plays from the outside (hold.sh with SIDE=): it only waits for that to end.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # not proven yet
export FNX_DS41_POOL_POSITIONS=${POOL:-393216}
export FNX_DS41_SERVER_PIPE=${PIPE:-1} SERVE_LIMIT=1000
[[ -n ${REHEARSAL:-} ]] && { echo 0 > /out/side.rc; touch /out/side.done; }
python3 /bench/served_steps.py poly "${STEP_LIMIT:-14000}:until [ -e /out/side.done ]; do sleep 2; done; exit \$(cat /out/side.rc)"; rc=$?
say "poly rc=$rc"
exit "$rc"
