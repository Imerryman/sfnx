#!/usr/bin/env bash
# The tests that scripts/inside.sh does not build: each kernel at the edge of mapped memory and with NaNs, the i-quants' kernels, the pool's threads stopped anywhere and
# at chosen points, asleep, a thread refused, a guess of more than 8 million pieces, and ThreadSanitizer, AddressSanitizer and UBSan over them. On a CI machine, never on the development host: ci-remote runs a folder's
# scripts/ci-local.sh, so give it a copy of this folder whose ci-local.sh is this file:
#   cp -r . /some/copy && cp scripts/extra.sh /some/copy/scripts/ci-local.sh && CI_REMOTE_EST_CPUS=4 CI_REMOTE_EST_MIB=6000 ci-remote /some/copy
set -euo pipefail
if [[ ${INSIDE:-} != 1 ]]; then
  cd "$(dirname "$0")/.."; name=pool-anew-extra-$$
  trap 'docker kill "$name" > /dev/null 2>&1 || true' EXIT TERM INT
  # (seccomp: ThreadSanitizer needs an address space that is not randomised, and setarch the call that Docker's filter refuses)
  docker run --rm --name "$name" --label "com.docker.compose.project.config_files=${TMPDIR:-/tmp}/pool" --cpus=4 --memory=5g --memory-swap=5g --security-opt seccomp=unconfined \
    --mount "type=bind,src=$PWD,dst=/src,readonly" --env INSIDE=1 nvidia/cuda:12.9.1-devel-ubuntu24.04 bash "/src/scripts/$(basename "$0")"
  exit
fi
{ apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends g++-14 git ca-certificates; } > /tmp/apt.log 2>&1 || { tail -20 /tmp/apt.log; exit 1; }
cp -r /src /w && cd /w && mkdir -p bin
git init -q /l && git -C /l fetch -q --depth 1 https://github.com/ggml-org/llama.cpp a37cc46104eb50900d5ab4a9ba02a0abdac039db && git -C /l checkout -q FETCH_HEAD
G=/l/ggml F="-O2 -std=c++17 -Wall -mavx2 -mfma -mf16c -ffp-contract=off -pthread -DFNX_27B=0 -DFNX_35B=0 -DFNX_NANO=0 -DFNX_DS41=1 -DFNX_NCARD=6 -I$G/include -I$G/src"
gcc-14 -O2 -std=c11 -c -o q.o $G/src/ggml-quants.c -I$G/include -I$G/src -I$G/src/ggml-cpu
# plain, thread, address + undefined
declare -A X=([p]="" [t]="-g -fsanitize=thread -Wno-tsan" [a]="-g -fsanitize=address,undefined -fno-sanitize-recover=undefined")
one() { g++-14 $F ${X[$1]} -c -o $1.$(basename $2 .cpp).o $2; }; export -f one; export F; export XP="${X[p]}" XT="${X[t]}" XA="${X[a]}"
{ for v in p t a; do for f in src/cpu_pool src/numa_arena tools/cpu_pool_extra_test tools/cpu_pool_order_test tools/cpu_kernel_test; do echo "$v $f.cpp"; done; done; echo "a tools/cpu_iq_test.cpp"; } |
  xargs -P 4 -L 1 bash -c 'declare -A X=([p]="$XP" [t]="$XT" [a]="$XA"); one "$0" "$1"'
for v in p t a; do
  g++-14 $F ${X[$v]} -o bin/extra_$v $v.cpu_pool_extra_test.o $v.cpu_pool.o $v.numa_arena.o q.o; g++-14 $F ${X[$v]} -o bin/kernel_$v $v.cpu_kernel_test.o
  g++-14 $F ${X[$v]} -o bin/order_$v $v.cpu_pool_order_test.o $v.numa_arena.o q.o   # (src/cpu_pool.cpp is in it)
done
g++-14 $F ${X[a]} -o bin/iq_a a.cpu_iq_test.o
echo "built in $SECONDS s"
rc=0
# each row's commands at the same time, no more than the 4 CPUs bear; their output one after another
row() {
  local i=0 pids=() c
  for c in "$@"; do $c > /tmp/row.$i 2>&1 & pids+=($!); i=$((i + 1)); done
  for i in "${!pids[@]}"; do local r=0; wait ${pids[$i]} || r=$?; echo "== ${@:$((i + 1)):1}"; cat /tmp/row.$i; ((r == 0)) || { echo "exit $r"; rc=1; }; done
}
row bin/kernel_p bin/kernel_a "bin/extra_a --guess" bin/iq_a
row "bin/extra_p" "bin/order_p"
row "bin/extra_a --stalls" "bin/order_a"
# (On four CPUs: spread over all of the machine's, its 36 spinning threads use up the container's quota in a few ms of every 100 and then all
# stand still. 150 batches took 52 s so, and 5 s like this)
row "setarch -R taskset -c 0-3 bin/extra_t --tsan"
row "setarch -R taskset -c 0-3 bin/order_t"
row "bin/extra_p --wide"   # (4 GB)
exit $rc
