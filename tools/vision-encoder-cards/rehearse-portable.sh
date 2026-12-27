#!/usr/bin/env bash
# Run on a Broadwell CI VM against the assembled card bundle before publishing it.
set -euo pipefail
build=$(realpath "${1:?assembled card bundle}")
here=$(dirname "$(realpath "$0")")
image=${DS41_REHEARSAL_IMAGE:-nvidia/cuda:12.9.1-devel-ubuntu24.04}
out=$(mktemp -d)
trap 'for file in "$out/worker.out" "$out/worker.log" "$out/tiny.sve"; do [[ ! -e "$file" ]] || unlink "$file"; done; rmdir "$out"' EXIT

flags=$(grep -m1 '^flags[[:space:]]*:' /proc/cpuinfo)
for flag in avx2 fma f16c bmi2; do
    [[ " $flags " == *" $flag "* ]] || { echo "rehearsal host lacks $flag"; exit 1; }
done
if grep -qE ' (avx512[^ ]*|avx_vnni)( |$)' <<< "$flags"; then
    echo 'rehearsal needs the Broadwell feature set, with AVX-512 and AVX-VNNI absent'
    exit 1
fi
grep -m1 '^model name' /proc/cpuinfo
(cd "$build" && sha256sum --check --quiet SHA256SUMS)
python3 "$here/check_x86.py" "$build" --exceptions "$here/broadwell-exceptions.json"

# The CUDA build needs the driver soname even on its CPU path. A driver stub
# supplies it in this GPU-free container, without changing the staged files.
printf '%s\n' 'ENC /bundle/vision-oracle/tiny.png /out/tiny.sve' QUIT |
    docker run --rm -i --network none --runtime runc --user "$(id -u):$(id -g)" --ulimit core=0 \
        --env CUDA_VISIBLE_DEVICES= --env NVIDIA_VISIBLE_DEVICES=void \
        --mount "type=bind,src=$build,dst=/bundle,readonly" --mount "type=bind,src=$out,dst=/out" \
        --entrypoint /bin/bash "$image" -ec '
            mkdir /tmp/ds41-driver
            ln -s /usr/local/cuda/lib64/stubs/libcuda.so /tmp/ds41-driver/libcuda.so.1
            export LD_LIBRARY_PATH=/bundle/lib/sm70:/tmp/ds41-driver:/usr/local/cuda/lib64
            LD_DEBUG=libs exec /bundle/bin/sfnx-vision-ds41-sm70 --mmproj /bundle/models/mmproj-F16.gguf --threads 4 --flash-attn off
        ' > "$out/worker.out" 2> "$out/worker.log" || {
            cat "$out/worker.out"
            tail -70 "$out/worker.log"
            exit 1
        }
cat "$out/worker.out"
grep -q 'calling init: /bundle/lib/sm70/libggml-cpu\.so\.1' "$out/worker.log"
grep -q 'on the CPU, 4 threads' "$out/worker.log"
python3 - "$out" <<'PY'
from array import array
from math import isfinite
from pathlib import Path
from struct import unpack
import sys

out = Path(sys.argv[1])
ready, reply = (out / "worker.out").read_text().splitlines()
assert ready == "READY 5120", ready
ok, rows, nx, ny, elapsed = reply.split()
assert ok == "OK" and rows == nx and ny == "1" and int(elapsed) > 0, reply
with (out / "tiny.sve").open("rb") as record:
    count = int(rows)
    assert unpack("<5i", record.read(20)) == (0x31455653, count, count, 1, 5120)
    values = array("f", record.read())
    assert count == 194 and len(values) == count * 5120 and all(map(isfinite, values))
PY
(cd "$build" && sha256sum bin/sfnx-vision-ds41-sm70 lib/sm70/libggml-cpu.so.1 SHA256SUMS)
echo 'PASS exact staged worker and libggml-cpu encoded 194 rows on Broadwell without a GPU'
