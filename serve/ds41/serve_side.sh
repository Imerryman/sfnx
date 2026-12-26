#!/usr/bin/env bash
# hold.sh's SIDE for a server that somebody else's clients use: the recorder beside it (figures only, no text of anybody's requests, in OUT/rec), and the port on this box's loopback until OUT/enough or MINUTES (relay.py).
here=$(dirname "$(realpath "$0")")
NO_TEXT=1 nice -n 5 taskset -c 35,71 python3 "$here/poly_record.py" host "$1" "$2" > "$1/record.log" 2>&1 < /dev/null &
exec python3 "$here/relay.py" "$1" "$2"
