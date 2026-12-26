#!/usr/bin/env bash
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true ]]
root=$PWD
source_dir="$root/tools/vision-draft-cards"
build="$RUNNER_TEMP/vision-draft-fixture"
mkdir -p "$build"/{bin,data,models,pictures,tools,proof/fixtures} "$RUNNER_TEMP/vision-draft-output"
cp -a data/tokenizer-ds41 "$build/data/"
cp -a front "$build/"
cp tools/ids_prompt.py "$build/tools/"
cp -a "$source_dir" "$build/tools/"
cp "$source_dir/"*.sh "$build/"
cp "$root/tools/card-vision-proof/payload/engine.py" "$build/tools/vision-draft-cards/"
for exe in sfnx-running-proof sfnx-vision-draft-proof sfnx-vision-ds41-sm70; do
    install -m 755 "$source_dir/stand-in.py" "$build/bin/$exe"
done
cat > "$build/q2-profile.json" <<'JSON'
{"args":["--native","models/fixture-Q2.gguf","--batch","10"],"env":{}}
JSON
python3 - "$build" <<'PY'
from pathlib import Path
import struct
import sys
from PIL import Image
folder = Path(sys.argv[1]) / "pictures"
for name, color in [("red-square", "red"), ("arrow", "blue"), ("screenshot", "white")]:
    Image.new("RGB", (80, 80), color).save(folder / f"{name}.png")
proof = folder.parent / "proof"
for name in ("edits", "intervals", "rate-limiter", "toposort", "ttl-cache"):
    initial = struct.pack("<4sIi2ii", b"LGR1", 64, 2, 0, 223, 16)
    row = struct.pack("<if", 223, 0.0) + struct.pack("<if", 223, 0.0) * 64
    (proof / "fixtures" / f"{name}.lgr").write_bytes(initial + row * 16)
n = 65552
(proof / "fixtures/long-agent.bin").write_bytes(struct.pack("<I6sIq", 6, b"tokens", 1, n) +
                                              struct.pack("<f", 223.0) * n)
PY
sha256sum "$build/bin/sfnx-running-proof" | cut -d' ' -f1 > "$build/proof/running-proof.sha256"
export PREFIX="$build" VD_OUT="$RUNNER_TEMP/vision-draft-output" SCREENSHOT=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="$build"
python3 "$source_dir/test_policy.py"
"$build/vision-draft-cards.sh"
find "$VD_OUT" -type f -name '*.stderr' -exec cat {} +

export VD_OUT="$RUNNER_TEMP/join8c/pass"
mkdir -p "$VD_OUT"
"$build/join8c-cards.sh"
grep -Fx 'SERVE join8c-vision FNX_DS41_VISION_DRAFTS=1' "$VD_OUT/summary.txt"

export VD_OUT="$RUNNER_TEMP/join8c/fail-A"
mkdir -p "$VD_OUT"
touch "$build/proof/bad-A"
if "$build/join8c-cards.sh"; then exit 1; fi
grep -Fx 'VERDICT B SKIP' "$VD_OUT/summary.txt"
grep -Fx 'SERVE join8b-lanes10-vision' "$VD_OUT/summary.txt"
rm "$build/proof/bad-A"

export VD_OUT="$RUNNER_TEMP/join8c/fail-B"
mkdir -p "$VD_OUT"
touch "$build/proof/bad-B"
if "$build/join8c-cards.sh"; then exit 1; fi
grep -Fx 'SERVE join8c-vision FNX_DS41_VISION_DRAFTS=0' "$VD_OUT/summary.txt"
