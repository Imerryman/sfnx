#!/usr/bin/env bash
set -euo pipefail
cd /trace
export TMPDIR=/trace
kit=$(cd -- "$(dirname -- "$0")" && pwd)
# shellcheck source=tool-pin.sh
source "$kit/tool-pin.sh"
nsys=/nsight/$NSYS_PREFIX/target-linux-x64/nsys
shopt -s nullglob
for input in graph*.nsys-rep node*.nsys-rep; do
    "$nsys" export --type=sqlite --output="${input%.nsys-rep}.sqlite" "$input"
done
python3 /kit/evaluate.py /trace --require-complete
