#!/usr/bin/env bash
# draft_windows.sh RUN...: the windows of agent_bench.py's runs with FNX_BATCH_TRACE=1, thinking and answers apart (draft_windows.py): RUN/LABEL.windows.jsonl.gz and RUN/LABEL.windows.md for each label.
# TREE: a build's folder (front/, data/); SITE: the front end's Python packages. On the tests' cores, without a card or a network.
set -euo pipefail
here=$(dirname "$(realpath "$0")") tree=$(realpath "${TREE:?the build whose front/ and data/ to use}")
for run in "$@"; do
    run=$(realpath "$run")
    for t in "$run"/*.turns.jsonl; do
        [[ -e $t ]] || continue
        l=$(basename "$t" .turns.jsonl)
        grep -qm1 "^batch acceptance" "$run/$l.engine.log" || { echo "$(basename "$run")/$l: no line a window (FNX_BATCH_TRACE=1)"; continue; }
        docker run --rm --pull=never --runtime runc --network none --cpuset-cpus "${CPUS:-35,71}" --memory 3g --cgroup-parent=tests.slice --user "$(id -u):$(id -g)" --entrypoint python3 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/site \
            --mount "type=bind,src=$(realpath "${SITE:-$here/../bench/site}"),dst=/site,readonly" --mount "type=bind,src=$tree/front,dst=/x/front,readonly" --mount "type=bind,src=$tree/data,dst=/x/data,readonly" --mount "type=bind,src=$here,dst=/x/serve/ds41,readonly" \
            --mount "type=bind,src=$run,dst=/run/it,readonly" "${IMAGE:-sfnx-run:cuda12.9.1}" /x/serve/ds41/thinking_tokens.py "/run/it/$l.turns.jsonl" "/run/it/$l.said.jsonl" > "$run/$l.thinking.jsonl"
        taskset -c "${CPUS:-35,71}" nice -n 10 python3 "$here/draft_windows.py" "$run/$l.engine.log" "$run/$l.thinking.jsonl" "$run/$l.windows.jsonl.gz" > "$run/$l.windows.md"
        echo "== $(basename "$run")/$l"; sed -n 1,11p "$run/$l.windows.md"
    done
done
