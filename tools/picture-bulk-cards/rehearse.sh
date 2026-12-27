#!/usr/bin/env bash
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true ]]
probe="$PWD/tools/picture-bulk-cards"
draft="$PWD/tools/vision-draft-cards"
build="$RUNNER_TEMP/picture-bulk-fixture"
mkdir -p "$build"/{bin,data,models,tools} "$RUNNER_TEMP/picture-bulk-output"
python3 "$probe/rehearse_quality.py" | tee "$RUNNER_TEMP/picture-bulk-bootstrap.txt"
cp -a data/tokenizer-ds41 "$build/data/"
cp -a front "$build/"
cp -a "$probe" "$draft" "$build/tools/"
cp tools/ids_prompt.py "$build/tools/"
cp "$probe/picture-bulk-cards.sh" "$build/"
python3 "$probe/fixture.py" "$draft/stand-in.py" "$build/bin/sfnx-picture-bulk-proof"
cp "$build/bin/sfnx-picture-bulk-proof" "$build/bin/sfnx-vision-ds41-sm70"
cat > "$build/q2-profile.json" <<'JSON'
{"args":["--native","models/fixture-Q2.gguf","--batch","10"],"env":{}}
JSON
cd "$build"
sha256sum bin/sfnx-picture-bulk-proof tools/ids_prompt.py tools/picture-bulk-cards/{run,quality,passages}.py tools/vision-draft-cards/run.py > PICTURE-BULK-PROOF.sha256
export PREFIX="$build" VD_OUT="$RUNNER_TEMP/picture-bulk-output"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
"$build/picture-bulk-cards.sh"
for item in 'VERDICT RESUME PASS' 'PASS pooled accuracy tokens=768' 'PASS planted engram' 'PASS planted other-lane' 'bias proof repeat_exact=True bias_differs=True' 'layer0_exact=True' 'VERDICT ACCURACY PASS' 'SERVE join8d --vision-drafts --vision-bulk'; do
    grep -F "$item" "$VD_OUT/summary.txt"
done
cat "$RUNNER_TEMP/picture-bulk-bootstrap.txt" >> "$VD_OUT/summary.txt"

mkdir -p proof
reject() {
    local fault=$1 wanted=$2 other=$3 into="$RUNNER_TEMP/picture-$1-output"
    mkdir -p "$into"
    touch "proof/$fault"
    if VD_OUT="$into" "$build/picture-bulk-cards.sh"; then
        echo "planted $fault passed" >&2
        exit 1
    fi
    rm "proof/$fault"
    grep -F "VERDICT $wanted FAIL" "$into/summary.txt"
    grep -Fx "VERDICT $other PASS" "$into/summary.txt"
    grep -Fx 'SERVE join8d --vision-drafts' "$into/summary.txt"
    rm "$into"/*.f32
}
rm "$VD_OUT"/*.f32
reject missing-bias ACCURACY RESUME
reject bad-state RESUME ACCURACY
