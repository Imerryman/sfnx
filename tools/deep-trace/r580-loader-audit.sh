#!/usr/bin/env bash
set -euo pipefail
chosen=$1
output=$2
work=$3
mkdir -p "$output" "$work"
export CUDA_VISIBLE_DEVICES=
driver_deb=libnvidia-compute-580_580.178.04-1ubuntu1_amd64.deb
newer_deb=nsight-systems-2025.3.2_2025.3.2.367-1_amd64.deb
base=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64

fetch() {
    local name=$1 hash=$2 folder=$3
    curl --fail --silent --show-error --location --max-time 80 "$base/$name" -o "$work/$name"
    printf '%s  %s\n' "$hash" "$work/$name" | sha256sum -c -
    dpkg-deb -x "$work/$name" "$folder"
}
fetch "$driver_deb" a35704837e1ff2ce1263f572ed59b51e2d58558dfe8cf3ac23bbf6e39f361f92 "$work/r580"
fetch "$newer_deb" 3ce596e05bfaafd8e23db5e57672096c27ed4331929f6709b64eaaf37a5f4384 "$work/newer"
g++-14 -O2 tools/deep-trace/r580-loader-probe.cpp -o "$work/probe" -ldl
driver=$(find "$work/r580" -name 'libcuda.so.580.178.04' -print -quit)
[[ -n $driver ]]
if [[ ! -e ${driver%/*}/libcuda.so.1 ]]; then
    ln -sfn "${driver##*/}" "${driver%/*}/libcuda.so.1"
fi
newer=$work/newer/opt/nvidia/nsight-systems/2025.3.2/target-linux-x64/nsys

for entry in "2025.3.1.90:$chosen" "2025.3.2.367:$newer"; do
    label=${entry%%:*}
    nsys=${entry#*:}
    prefix="$output/$label"
    # Set the driver path for this CPU probe. Nsight picks its own CUPTI.
    timeout 12s "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --stats=false \
        --env-var="LD_LIBRARY_PATH=${driver%/*}" -o "$prefix" "$work/probe" > "$prefix.log" 2>&1 || :
    if [[ -f $prefix.nsys-rep ]]; then
        "$nsys" export --type=sqlite --output="$prefix.sqlite" "$prefix.nsys-rep" >> "$prefix.log" 2>&1
        python3 - "$prefix.sqlite" >> "$prefix.log" <<'PY'
import sqlite3
import sys

with sqlite3.connect(sys.argv[1]) as db:
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='DIAGNOSTIC_EVENT'").fetchone():
        for text, in db.execute("SELECT text FROM DIAGNOSTIC_EVENT WHERE text LIKE '%CUPTI%'"):
            print(text)
PY
    fi
    cat "$prefix.log"
done
