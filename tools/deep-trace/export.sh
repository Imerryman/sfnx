#!/usr/bin/env bash
set -euo pipefail
kit=$(cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source=tool-pin.sh
source "$kit/tool-pin.sh"
if [[ $# != 3 ]]; then
    echo "Usage: $0 RAW_DIRECTORY RESULT_DIRECTORY PATH_TO_NSYS" >&2
    exit 2
fi
raw=$(realpath -- "$1")
result=$(realpath -- "$2")
nsys=$(realpath -- "$3")
[[ -d $raw && -d $result && $result != "$raw" && $result != "$raw/"* ]]
work=$(mktemp -d)
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$work"' EXIT
export TMPDIR=$work

sqlite_ok() {
    [[ -s $1 ]] && [[ $(sqlite3 -readonly "$1" 'PRAGMA integrity_check;') == ok ]]
}

shopt -s nullglob
for mode in graph node; do
    if [[ -f $raw/$mode.jsonl ]]; then ln -s -- "$raw/$mode.jsonl" "$work/"; fi
done
status=0
for input in "$raw"/graph*.nsys-rep "$raw"/node*.nsys-rep; do
    name=${input##*/}
    name=${name%.nsys-rep}.sqlite
    if sqlite_ok "$raw/$name"; then
        ln -s -- "$raw/$name" "$work/$name"
        printf '%s: verified and reused archived SQLite\n' "$name"
    elif "$nsys" --version > "$work/nsys-version.txt" && nsys_version_ok "$work/nsys-version.txt" &&
            "$nsys" export --type=sqlite --output="$work/$name" "$input" && sqlite_ok "$work/$name"; then
        printf '%s: exported and verified SQLite\n' "$name"
    else
        echo "$name: export failed or SQLite is incomplete" >&2
        if [[ -f $work/$name ]]; then unlink "$work/$name"; fi
        status=1
    fi
done
python3 "$kit/evaluate.py" "$work" --require-complete || status=$?
for file in evaluation.md evaluation.json windows.jsonl; do
    if [[ -f $work/$file ]]; then cp -- "$work/$file" "$result/"; fi
done
exit "$status"
