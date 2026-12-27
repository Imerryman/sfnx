#!/usr/bin/env bash
# polyglot_metrics.sh RUN POLYDIR OUTDIR PART...: polyglot_metrics.py on the box the runs are on, in the server's image (it has what the tokenizer needs), without a card or a network, on the
# tests' cores. TREE: a build's folder (front/, data/); TOKENIZER: its tokenizer's name (tokenizer-ds41; Flash-Next's: tokenizer); SITE: the front end's Python packages (BASE/bench/site).
set -euo pipefail
here=$(dirname "$(realpath "$0")") run=$1 poly=$(realpath "$2") out=$(mkdir -p "$3" && realpath "$3"); shift 3
tree=$(realpath "${TREE:?the build whose front/ and data/ to use}"); parts=(); for p in "$@"; do parts+=("$(realpath "$p")"); done
mounts=(); for p in "${parts[@]}"; do mounts+=(--mount "type=bind,src=$p,dst=$p,readonly"); done
exec docker run --rm --pull=never --runtime runc --network none --cpuset-cpus "${CPUS:-35,71}" --memory 3g --cgroup-parent=tests.slice --user "$(id -u):$(id -g)" --entrypoint python3 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/site --mount "type=bind,src=$(realpath "${SITE:-$here/../bench/site}"),dst=/site,readonly" \
    -e TOKENIZER="/x/data/${TOKENIZER:-tokenizer-ds41}" --mount "type=bind,src=$tree/front,dst=/x/front,readonly" --mount "type=bind,src=$tree/data,dst=/x/data,readonly" --mount "type=bind,src=$here,dst=/x/serve/ds41,readonly" \
    --mount "type=bind,src=$poly,dst=$poly,readonly" --mount "type=bind,src=$out,dst=/out" "${mounts[@]}" "${IMAGE:-sfnx-run:cuda12.9.1}" /x/serve/ds41/polyglot_metrics.py "$run" "$poly" /out "${parts[@]}"
