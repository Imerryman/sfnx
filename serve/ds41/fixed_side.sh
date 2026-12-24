#!/usr/bin/env bash
# fixed_side.sh OUT CONTAINER: the referee's half of a run with fixed replies, hold.sh's SIDE. Once the engine answers, script_bench.py plays (or records) from a container of its own that shares the engine's network and nothing else: only there are the scripts (R/scripts as
# /scripts) and the sets (R/bench as /bench). CLIENT: its command. Everything it writes stays in R/clients/RUN; OUT gets its record of requests, its lines for the summary and its exit code when all is over. CPUs 17, 53, 35 and 71 are the ones the engine's pool leaves free.
set -uo pipefail
out=$1 cname=$2 R=${ROUND2:-$HOME/sfnx-test/ds41-bench/round2}; mine=$R/clients/$(basename "$out")
end() { docker kill "$cname-client" > /dev/null 2>&1; [[ -e $out/client.rc ]] || echo 9 > "$out/client.rc"; touch "$out/side.done"; }
trap end EXIT; trap 'exit 143' TERM INT HUP
echo "$CLIENT" > "$out/client.txt"   # (which load this is, whatever becomes of it: an attempt that ends early is one too)
mkdir -p "$mine" "$R/scripts" || exit 1
until compgen -G "$out/*.ready" > /dev/null; do sleep 1; (( SECONDS < 60 )) || docker inspect "$cname" > /dev/null 2>&1 || exit 1; done
docker inspect -f '{{range .Mounts}}{{.Source}} {{.Destination}} {{.RW}}{{println}}{{end}}' "$cname" > "$out/mounts.txt"   # what the engine's container sees: script_score.py holds it against the manifest
# shellcheck disable=SC2086   # (CLIENT is a command line)
docker run --rm --pull=never --name "$cname-client" --runtime runc --network "container:$cname" --cpuset-cpus "${CLIENT_CPUS:-17,53,35,71}" --memory 4g --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges --env HOME=/tmp --env PYTHONPATH=/bench/site --env PYTHONDONTWRITEBYTECODE=1 \
    --mount "type=bind,src=$R/bench,dst=/bench,readonly" --mount "type=bind,src=$R/scripts,dst=/scripts,readonly" --mount "type=bind,src=$mine,dst=/client" --entrypoint python3 "${IMAGE:-sfnx-run:cuda12.9.1}" \
    /bench/script_bench.py $CLIENT --label script --out /client > "$mine/client.out" 2>&1 & wait $!; rc=$?
[[ -e $mine/script.k.jsonl ]] && cp "$mine/script.k.jsonl" "$out/"
[[ -e $mine/summary.txt ]] && cat "$mine/summary.txt" >> "$out/summary.txt" || tail -3 "$mine/client.out" >> "$out/summary.txt"
echo "$rc" > "$out/client.rc"
