#!/usr/bin/env bash
# squeeze_log.sh FILE [MIB]: a log that is still being written, kept small: each MIB (64) of it goes to FILE.NNN.zst, is read back and compared, and only then its place in FILE is given back
# (a hole: the writer goes on at its own offset and notices nothing). It ends when the run has (rc beside FILE), with the rest squeezed and FILE deleted.
# All of it again: cat FILE.*.zst | zstd -dc. Under KEEP_GB (60) of free disk nothing more is kept, and that is said.
set -euo pipefail
f=$(realpath "$1") step=$(( ${2:-64} << 20 )) at=0 n=0
part() { dd if="$f" iflag=skip_bytes,count_bytes skip="$1" count="$2" bs=1M status=none; }
squeeze() {   # AT COUNT
    local z; z=$(printf '%s.%03d.zst' "$f" "$n")
    if (( $(df -BG --output=avail "$f" | tail -1 | tr -dc 0-9) < ${KEEP_GB:-60} )); then echo "$(date -u +%T) little disk left: bytes $1 to $(($1 + $2)) not kept"; return; fi
    part "$1" "$2" | nice -n 10 zstd -q -10 -T1 -f -o "$z"
    part "$1" "$2" | cmp - <(zstd -dc "$z")
    n=$((n + 1))
}
while :; do
    over=0; [[ -e $(dirname "$f")/rc ]] && over=1
    while (( $(stat -c %s "$f") - at >= step )); do squeeze $at $step; fallocate -p -o $at -l $step "$f"; at=$((at + step)); done
    if (( over )); then
        rest=$(( $(stat -c %s "$f") - at )); if (( rest > 0 )); then squeeze $at $rest; fi
        rm "$f"; echo "$(date -u +%T) $(basename "$f"): $((at + rest)) bytes in $n parts, $(du -cb "$f".*.zst | tail -1 | cut -f1) squeezed"; exit 0
    fi
    sleep "${EVERY:-30}"
done
