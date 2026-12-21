#!/usr/bin/env bash
# Run only on the CI VM. These calls stop before a frontend can start.
set -euo pipefail
fixture=$(realpath "$1")
image=sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
binds=()
writable=()
for file in "$fixture"/r5/*; do
    dst="/benchmark/${file##*/}"
    binds+=(--mount "type=bind,src=$file,dst=$dst,readonly")
    if [[ "${file##*/}" == benchmark.py ]]; then
        writable+=(--mount "type=bind,src=$file,dst=$dst")
    else
        writable+=(--mount "type=bind,src=$file,dst=$dst,readonly")
    fi
done

refusal() {
    local expected=$1 output rc=0
    shift
    output=$(timeout 20 docker run --pull=never --rm --runtime=runc --network=none --cap-drop=ALL \
        --security-opt=no-new-privileges --read-only --pids-limit=32 --memory=128m --memory-swap=128m --cpus=1 \
        --user "$(id -u):$(id -g)" -e NVIDIA_VISIBLE_DEVICES=void \
        --mount "type=bind,src=$fixture/tools/trace,dst=/trace-runner,readonly" "$@" \
        --entrypoint /bin/sh "$image" -ec '
            test ! -e /dev/nvidiactl
            exec python -IB /trace-runner/capture_phase.py run --run mount-fixture
        ' 2>&1) || rc=$?
    if [[ "$rc" != 1 ]] || ! grep -Fq "$expected" <<<"$output"; then
        printf '%s\n' "$output" >&2
        return 1
    fi
    printf 'PASS real CPU container runner entry: %s\n' "$expected"
}

refusal "parent admission mount is missing" "${binds[@]}"
refusal "missing exact read-only R5 file bind: /benchmark/benchmark.py" "${writable[@]}"
refusal "missing exact read-only R5 file bind: /benchmark/benchmark.py" \
    --mount "type=bind,src=$fixture/r5,dst=/benchmark,readonly"
