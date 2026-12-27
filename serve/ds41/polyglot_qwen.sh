# Run a Qwen benchmark profile through hold.sh with SIDE=polyglot_side.sh.
# Pass CONFIG=/bench/qwen.json (or a config relative to the mounted build root).
source /out/lib.sh
for v in ${!FNX_@}; do unset "$v"; done   # use the profile's own settings
export CONFIG="${CONFIG:?set CONFIG to the Qwen benchmark profile}" SERVE_LIMIT=600
[[ -n ${REHEARSAL:-} ]] && { echo 0 > /out/side.rc; touch /out/side.done; }
python3 /bench/served_steps.py poly "${STEP_LIMIT:-14000}:until [ -e /out/side.done ]; do sleep 2; done; exit \$(cat /out/side.rc)"; rc=$?
say "poly rc=$rc"
exit $rc
