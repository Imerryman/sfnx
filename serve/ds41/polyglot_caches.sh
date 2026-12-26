#!/usr/bin/env bash
# polyglot_caches.sh fill | check: what five of Polyglot's exercises fetch from a network while they are tested (gigasecond, grep and simple-cipher in
# Rust, hangman and rest-api in Java), kept in POLYGLOT/cargo and POLYGLOT/gradle-home for runs that have none. The image stays the one of the recorded
# Qwen runs. fill has the network and touches only the pristine exercises; check has the reference solutions of ten exercises, those five among
# them, pass without a network. Both on CPUS (35,71), in a container that is gone afterwards.
set -euo pipefail
P=${POLYGLOT:-$HOME/sfnx-test/ds41-bench/polyglot}; mkdir -p "$P/cargo" "$P/gradle-home"
in_image() { docker run --rm --pull=never --cpuset-cpus "${CPUS:-35,71}" --memory ${CACHE_MEM:-3g} --pids-limit 2048 --cap-drop ALL --security-opt no-new-privileges -u "$(id -u):$(id -g)" -v "$P:/work" -e HOME=/work \
    -e CARGO_HOME=/work/cargo -e GRADLE_USER_HOME=/work/gradle-home "$@"; }
case ${1:-} in
fill) in_image --entrypoint bash aider-polyglot:5dc9490 -ec '
    S=/aider/tmp.benchmarks/polyglot-benchmark T=$(mktemp -d)
    cp -rn /usr/local/gradle-home/. /work/gradle-home/
    for e in gigasecond grep simple-cipher; do cp -r $S/rust/exercises/practice/$e $T/; (cd $T/$e && cargo fetch; if [ -f .meta/Cargo-example.toml ]; then cp .meta/Cargo-example.toml Cargo.toml; cargo fetch; fi); done   # what the reference solutions want too, for check
    for e in hangman rest-api; do cp -r $S/java/exercises/practice/$e $T/; (cd $T/$e && ./gradlew --no-daemon -q dependencies --configuration testRuntimeClasspath | tail -2; ./gradlew --no-daemon -q testClasses || true); done';;
check) in_image --network none -e CARGO_NET_OFFLINE=true --entrypoint bash aider-polyglot:5dc9490 -c '
    S=/aider/tmp.benchmarks/polyglot-benchmark T=$(mktemp -d) bad=0
    for e in rust/gigasecond rust/grep rust/simple-cipher java/hangman java/rest-api java/affine-cipher go/connect javascript/affine-cipher cpp/allergies python/phone-number; do
        l=${e%%/*} n=${e#*/}; mkdir -p $T/$l; cp -r $S/$l/exercises/practice/$n $T/$l/; cd $T/$l/$n; t0=$SECONDS
        python3 -c "
import json, pathlib, re, shutil
f = json.load(open(\".meta/config.json\"))[\"files\"]
for s, e in zip(f[\"solution\"], f.get(\"example\") or f.get(\"exemplar\") or []): shutil.copy(e, s)
c = pathlib.Path(\".meta/Cargo-example.toml\")
if c.exists(): shutil.copy(c, \"Cargo.toml\")
for t in f[\"test\"]:
    p = pathlib.Path(t)
    if t.endswith(\".java\"): p.write_text(re.sub(r\"@Disabled\([^)]*\)\s*\n\", \"\", p.read_text()))"
        case $l in rust) c="cargo test -- --include-ignored";; java) c="./gradlew test";; go) c="go test ./...";; javascript) c=/aider/benchmark/npm-test.sh;; cpp) c=/aider/benchmark/cpp-test.sh;; python) c=pytest;; esac
        if timeout 180 $c > $T/log 2>&1; then echo "$e right in $((SECONDS - t0)) s"; else echo "$e WRONG in $((SECONDS - t0)) s: $(tail -3 $T/log | tr "\n" " " | cut -c1-300)"; bad=1; fi
    done; exit $bad';;
*) sed -n 2,7p "$0"; exit 2;;
esac
