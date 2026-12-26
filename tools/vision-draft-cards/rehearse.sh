#!/usr/bin/env bash
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true ]]
root=$PWD
source_dir="$root/tools/vision-draft-cards"
build="$RUNNER_TEMP/vision-draft-fixture"
mkdir -p "$build"/{bin,data,models,pictures,tools} "$RUNNER_TEMP/vision-draft-output"
cp -a data/tokenizer-ds41 "$build/data/"
cp -a front "$build/"
cp tools/ids_prompt.py "$build/tools/"
cp -a "$source_dir" "$build/tools/"
cp "$source_dir/vision-draft-cards.sh" "$build/"
for exe in sfnx-vision-draft-proof sfnx-vision-ds41-sm70; do
    install -m 755 "$source_dir/stand-in.py" "$build/bin/$exe"
done
cat > "$build/q2-profile.json" <<'JSON'
{"args":["--native","models/fixture-Q2.gguf","--batch","10"],"env":{}}
JSON
python3 - "$build" <<'PY'
from pathlib import Path
import sys
from PIL import Image
folder = Path(sys.argv[1]) / "pictures"
for name, color in [("red-square", "red"), ("arrow", "blue"), ("screenshot", "white")]:
    Image.new("RGB", (80, 80), color).save(folder / f"{name}.png")
PY
export PREFIX="$build" VD_OUT="$RUNNER_TEMP/vision-draft-output" SCREENSHOT=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="$build"
python3 "$source_dir/test_policy.py"
"$build/vision-draft-cards.sh"
find "$VD_OUT" -type f -name '*.stderr' -exec cat {} +
