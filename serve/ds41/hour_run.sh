#!/usr/bin/env bash
# hour_run.sh BUILD (on the host, a line of the queue): hour.sh on BUILD with the memory settings meant for daily use, then its report into RUN/hour.txt. If the run on fp16 sums (whole_context.sh) did not clear them, with fp32 sums, as the profile would then have it. hour.done: there is a judgement, good or not.
cd ~/sfnx-test/ds41-bench || exit; at=$PWD b=$(realpath "$1") sum=(); [[ $(cat "$(ls -td runs/*-whole-context | head -1)/rc") == 1 ]] && sum=(SUM32=1)
source b17/cards8.env; export CARDS MEM=250g DATA_GIB=176 SIDE=$at/serve/hour_side.sh BASE=$at/b17
echo "$b ${sum[*]}"; flock -w 7200 ~/sfnx-test/gpu-test.lock serve/hold.sh hour "$b" 4900 "$at/serve/hour.sh" MEM=250g DATA_GIB=176 "${sum[@]}"
r=$(ls -td runs/*-hour | head -1); python3 -B serve/hour_report.py "$r" > "$r/hour.txt" 2>&1; rc=$?; tail -4 "$r/hour.txt"; (( rc < 2 )) && touch hour.done; exit $rc
