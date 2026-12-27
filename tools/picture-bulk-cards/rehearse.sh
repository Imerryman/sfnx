#!/usr/bin/env bash
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true ]]
probe="$PWD/tools/picture-bulk-cards"
draft="$PWD/tools/vision-draft-cards"
python3 "$probe/rehearse_quality.py"
build="$RUNNER_TEMP/picture-bulk-fixture"
mkdir -p "$build"/{bin,data,models,pictures,tools} "$RUNNER_TEMP/picture-bulk-output"
cp -a data/tokenizer-ds41 "$build/data/"
cp -a front "$build/"
cp -a "$probe" "$draft" "$build/tools/"
cp tools/ids_prompt.py "$build/tools/"
cp "$probe/picture-bulk-cards.sh" "$build/"
python3 "$probe/fixture.py" "$draft/stand-in.py" "$build/bin/sfnx-picture-bulk-proof"
cp "$build/bin/sfnx-picture-bulk-proof" "$build/bin/sfnx-vision-ds41-sm70"
cp "$build/bin/sfnx-picture-bulk-proof" "$build/bin/sfnx-join8c-proof"
cat > "$build/q2-profile.json" <<'JSON'
{"args":["--native","models/fixture-Q2.gguf","--batch","10"],"env":{}}
JSON
python3 - "$build" <<'PY'
from pathlib import Path
import sys
from PIL import Image
folder = Path(sys.argv[1]) / "pictures"
Image.new("RGB", (1920, 1080), "#4e697a").save(folder / "screenshot.png")
Image.new("RGB", (80, 80), "red").save(folder / "red-square.png")
PY
cd "$build"
sha256sum bin/sfnx-picture-bulk-proof tools/ids_prompt.py tools/picture-bulk-cards/{run,quality}.py tools/vision-draft-cards/run.py > PICTURE-BULK-PROOF.sha256
sha256sum bin/sfnx-join8c-proof > JOIN8C-PROOF.sha256
export PREFIX="$build" VD_OUT="$RUNNER_TEMP/picture-bulk-output"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
"$build/picture-bulk-cards.sh"
for item in 'VERDICT TEXT PASS' 'PASS stopped read 32-row bulk at 4096' 'VERDICT RESUME PASS' 'VERDICT WINDOWS PASS' 'PASS combined accuracy fixed_tokens=1119' 'PASS screenshot accuracy fixed_tokens=192' 'PASS plan accuracy fixed_tokens=192' 'PASS planted text-bias' 'PASS planted engram' 'PASS planted other-lane' 'PASS screenshot/bulk beside six writers' 'PASS plan/bulk beside six writers' 'VERDICT PICTURE_BULK PASS' 'VERDICT ACCURACY PASS' 'VERDICT ENGINE PASS' 'SERVE join8d --vision-drafts --vision-bulk'; do
    grep -F "$item" "$VD_OUT/summary.txt"
done
install -d "$RUNNER_TEMP/picture-resume-output"
VD_OUT="$RUNNER_TEMP/picture-resume-output" PICTURE_BULK_CHECK=resume "$build/picture-bulk-cards.sh"
grep -Fx 'VERDICT RESUME PASS' "$RUNNER_TEMP/picture-resume-output/summary.txt"
grep -Fx 'VERDICT PICTURE_BULK SKIP resume-only run' "$RUNNER_TEMP/picture-resume-output/summary.txt"

mkdir -p proof
reject() {
    local fault=$1 verdict=$2 selection=$3 into="$RUNNER_TEMP/picture-$1-output"
    mkdir -p "$into"
    touch "proof/$fault"
    if VD_OUT="$into" "$build/picture-bulk-cards.sh"; then
        echo "planted $fault passed the full gate" >&2
        exit 1
    fi
    rm "proof/$fault"
    grep -Fx 'VERDICT TEXT PASS' "$into/summary.txt"
    grep -F "VERDICT $verdict" "$into/summary.txt"
    grep -Fx "SERVE $selection" "$into/summary.txt"
    if [[ $fault != engine-exit ]]; then
        grep -Fx 'VERDICT ACCURACY PASS' "$into/summary.txt"
    fi
}
reject bad-bulk 'PICTURE_BULK FAIL' 'join8d --vision-drafts'
reject bad-windows 'WINDOWS FAIL' 'join8c-vision-gate4 --vision-drafts'
reject engine-exit 'ENGINE SKIP' 'join8c-vision-gate4 --vision-drafts'
