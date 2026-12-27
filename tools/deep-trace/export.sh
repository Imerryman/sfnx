#!/usr/bin/env bash
set -euo pipefail
cd /trace
export TMPDIR=/trace
mapfile -t bins < <(find -L /nsight/opt/nvidia -type f -path '*/target-linux-x64/nsys')
[[ ${#bins[@]} == 1 ]]
nsys=${bins[0]}
shopt -s nullglob
for input in graph*.nsys-rep node*.nsys-rep; do
    "$nsys" export --type=sqlite --output="${input%.nsys-rep}.sqlite" "$input"
done
python3 /kit/evaluate.py /trace --require-complete
