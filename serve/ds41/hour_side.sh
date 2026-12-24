#!/usr/bin/env bash
# hold.sh's SIDE for hour.sh: the recorder (the engine's log with the time to a second, requests without anybody's text) and the memory every second. Both end with the container.
here=$(dirname "$(realpath "$0")")
NO_TEXT=1 nice -n 5 taskset -c 35,71 python3 "$here/poly_record.py" host "$1" "$2" > "$1/record.log" 2>&1 < /dev/null & a=$!
nice -n 5 taskset -c 35,71 python3 "$here/mem_side.py" "$1" "$2" > "$1/mem.log" 2>&1 < /dev/null & b=$!
trap 'kill $a $b 2> /dev/null' EXIT; trap 'exit 143' TERM INT HUP
wait $a $b
