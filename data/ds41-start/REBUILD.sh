#!/usr/bin/env bash
# REBUILD.sh SOURCES [OUT.bin]: data/expert-routes-ds41.bin again from the picks it was made of (README.md says which).
# Fails unless the result is the file in data/, byte for byte. SOURCES is a folder with the recordings, each condensed to
# one file by serve/ds41/placement.py: how often each expert of each layer was picked, no text. It is kept with the test
# runs, not here. PLACEMENT=FILE: that program from elsewhere. OUT.bin: where the result goes as well, the same or not; never
# the file in data/ itself.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
tool=${PLACEMENT:-$root/serve/ds41/placement.py} start=$root/data/expert-routes-ds41.bin
[[ $# -ge 1 && -d $1 ]] || { echo "usage: REBUILD.sh SOURCES [OUT.bin]" >&2; exit 2; }
[[ -f $tool ]] || { echo "REBUILD: no $tool; PLACEMENT=FILE says where it is" >&2; exit 2; }
[[ -z ${2:-} || ! $2 -ef $start ]] || { echo "REBUILD: $2 is what the result is compared with; it is not written" >&2; exit 2; }
made=$(mktemp); trap 'rm -f "$made"' EXIT

code="lru js rust csv sql review toposort edits intervals code2048 long_py"   # 11 texts, 2 in all
prose="story plan german letter tides maths long_doc"                         # 7 texts, 1 in all
mix=("$1/thinking.bin=1" "$1/answers.bin=2")
for n in $code; do mix+=("$1/text-$n.bin=0.181818"); done
for n in $prose; do mix+=("$1/text-$n.bin=0.142857"); done
mix+=("$1/replies.bin=1" "$1/reads-a.bin=0.5" "$1/reads-b.bin=0.5")
python3 "$tool" "$made" --cards eight --cut 20 "${mix[@]}"
same=0
cmp "$made" "$start" && echo "the same as data/expert-routes-ds41.bin, byte for byte" || same=1
[[ -z ${2:-} ]] || cat "$made" > "$2"
exit $same
