#!/usr/bin/env bash
# rehearse.sh on a CI VM, from a box that may run no tests: serve/ds41/rehearse_ci.sh TREE BENCH WORK.sh... (as rehearse.sh takes them; TREE without its
# programs), all the scripts at once. Prints a stamp a script for BENCH/rehearsed/ on the cards' box. It sends a folder of its own.
set -euo pipefail
tree=$(realpath "$1") bench=$(realpath "$2") here=$(dirname "$(realpath "$0")"); shift 2
stage=$(mktemp -d "${TMPDIR:-/tmp}/ds41-rehearsal.XXXXXX"); trap 'rm -rf "$stage"' EXIT
mkdir "$stage/scripts" "$stage/mine" "$stage/work"
cp -r --reflink=auto "$tree" "$stage/tree"; cp -r "$bench" "$stage/bench"; mkdir -p "$stage/tree/bin"; cp "$here"/*.{sh,py} "$stage/mine/"; cp "$@" "$stage/work/"
cat > "$stage/scripts/ci-local.sh" <<'IN'
#!/usr/bin/env bash
cd "$(dirname "$0")/.."
for w in work/*.sh; do ( bash mine/rehearse.sh tree bench "$w" > "$w.log" 2>&1; echo $? > "$w.rc" ) & done; wait
bad=0; for w in work/*.sh; do echo "== $(basename "$w") rc=$(cat "$w.rc")"; cat "$w.log"; [[ $(cat "$w.rc") == 0 ]] || bad=1; done; exit $bad
IN
[[ -n ${PREFIX:-} ]] && sed -i "2i export PREFIX=$PREFIX" "$stage/scripts/ci-local.sh"   # where the runs mount this tree, if not at DeepSeek's place
chmod +x "$stage/scripts/ci-local.sh"
CI_REMOTE_EST_MIB=${CI_REMOTE_EST_MIB:-3072} CI_REMOTE_EST_CPUS=${CI_REMOTE_EST_CPUS:-$((2 * $#))} ci-remote "$stage"   # (2 CPUs a script: rehearse.sh's containers)
