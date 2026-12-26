#!/usr/bin/env bash
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true ]]

root=$PWD
proof="$root/tools/card-vision-proof"
test_dir="$proof/rehearsal"
build="$RUNNER_TEMP/card-proof"
mkdir -p "$build"/{bin,data,models,oracle,pictures,proof/fixtures,serve/ds41}
cp -a front "$build/"
cp -a data/tokenizer-ds41 "$build/data/"
cp serve/ds41/judge.py "$build/serve/ds41/"
cp "$proof"/payload/*.sh "$build/"
cp "$proof"/payload/*.py "$build/proof/"
for exe in sfnx sfnx-baseline-proof sfnx-joint-proof sfnx-vision-ds41-sm70; do
    install -m 755 "$test_dir/stand-in.py" "$build/bin/$exe"
done
python3 "$test_dir/fixtures.py" "$build"
sudo install -d -o "$(id -u)" -g "$(id -g)" /out
g++ -std=c++17 -O2 -I"$proof" "$test_dir/score-test.cpp" -o "$RUNNER_TEMP/score-test"
SFNX_PROOF_DIR=/out "$RUNNER_TEMP/score-test"
export PREFIX="$build" REHEARSAL=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MODEL="$build/models/Q2_K_XL.gguf"
PYTHONPATH="$build:$build/proof" python3 "$test_dir/policy-tests.py"
"$build/joint-card-proof.sh"
PATH="$test_dir:$PATH" "$build/compare-card2.sh"
for script in joint-card-proof.sh compare-card2.sh; do
    printf 'rehearsed '
    sha256sum "$build/$script" | cut -c1-16
done
