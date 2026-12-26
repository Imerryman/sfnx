#!/usr/bin/env bash
# one_block.sh NAME=RUN[,RUN] ...: the served loads of the one build held against the first: turns an hour at equal work by windows and by turns, first words, longest wait, calls right, the stages' shares. Every load of an arm by itself, too.
cd "${BENCH_DIR:-$HOME/sfnx-test/ds41-bench}" || exit 1
P=${PHASES:-two six}; N="taskset -c 35,71 nice python3 -B"
echo "== turns an hour at equal work, by windows from the engine's log (window_rate.py --arms)"
$N serve/window_rate.py --arms --phases "${P// /,}" "$@" | awk '/^(two|three|four|six):/ {print substr($0, 1, 90); t = 0} /Turns an hour/ {t = 1} /^Windows a second/ {t = 0} t && /^\| [a-z]/ {print}'
echo "== by the clients' turns, 150 written and 350 read (turns_equal.py)"
$N serve/turns_equal.py "$@" 150 350 $P | grep -E "^\| (two|three|four|six) " | cut -c1-150
echo "== first words, waits, answers (no_loss.py)"
$N serve/no_loss.py "$@" $P
echo "== the stages"
for a in "$@"; do for r in $(tr , ' ' <<< "${a#*=}"); do $N serve/stage_share.py "$r" 2>/dev/null | grep -E " (two|three|four|six) " | sed "s/^/${a%%=*} /; s/, draft 0%//; s/stage //g" | cut -c1-210; done; done
