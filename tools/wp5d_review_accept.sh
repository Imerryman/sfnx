#!/bin/bash
# Targeted reviewer regressions; CPU only: run it on a build machine, never beside a serving engine.
set -euo pipefail
mkdir -p out/review
make FNX_MODEL=fnx FNX_NCARD=4 bin/sfnx_server_test bin/pipe_state_test bin/pipe_chan_test bin/ff_split_test bin/kv_layout_test
for program in sfnx_server_test pipe_state_test pipe_chan_test ff_split_test kv_layout_test; do
    timeout 60 "bin/$program" > "out/review/$program.log" 2>&1
done
prlimit --as=4294967296 timeout 300 python3 tools/wp5d_review_mutations.py
make FNX_MODEL=fnx FNX_NCARD=2 bin/ff_split_test bin/kv_layout_test
timeout 60 bin/ff_split_test > out/review/ff_split_test-f2.log 2>&1
timeout 60 bin/kv_layout_test > out/review/kv_layout_test-f2.log 2>&1
