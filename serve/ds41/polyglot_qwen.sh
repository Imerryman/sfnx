# Qwen Flash-Next on six cards (PR #38's head: bin/sfnx_r3 and bin/sfnx_stage_f2_r3) for Aider's Polyglot: hold.sh with its tree for a build,
#   PREFIX=/tree MODELS=/mnt/qwen-test/strata-models MOUNT=$HOME/sfnx-test/qfn6-opus/mtp-q4 SHM=6g MEM=120g NEED_GIB=140 ANY_SETTING=1
#   SIDE=polyglot_side.sh POLY_DIR=... POLY_MODEL=openai/qfn POLY_RUNS="qwen-high:high: qwen-medium:medium:80"
# /bench/qwen6-r3t.json: that build's bench config with reasoning_close_retry and FNX_BATCH_TRACE (a line a window: the drafts' odds), and without the service's sampling block, whose presence penalty is not the model
# card's. It only waits for the exercises to end. Its front end does not start a dead engine again: the run ends, and the next one goes on.
source /out/lib.sh
for v in $(compgen -e | grep "^FNX_"); do unset "$v"; done   # env.sh's are DeepSeek's
export CONFIG=/bench/qwen6-r3t.json SERVE_LIMIT=600
[[ -n ${REHEARSAL:-} ]] && touch /out/side.done
python3 /bench/served_steps.py poly "${STEP_LIMIT:-14000}:until [ -e /out/side.done ]; do sleep 2; done"; rc=$?
say "poly rc=$rc"
exit $rc
