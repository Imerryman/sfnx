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
for exe in sfnx sfnx-running-proof sfnx-vision-draft-proof sfnx-vision-ds41-sm70; do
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

(
    cd "$build"
    sha256sum bin/sfnx bin/sfnx-vision-draft-proof join8c-cards.sh > VISION-DRAFT-PROOF.sha256
)
export VD_OUT="$RUNNER_TEMP/join8c/pass"
mkdir -p "$VD_OUT"
"$build/join8c-cards.sh"
grep -Fx 'SERVE join8c-vision-gate3 FNX_DS41_VISION_DRAFTS=1' "$VD_OUT/summary.txt"

export VD_OUT="$RUNNER_TEMP/join8c/fail-A"
mkdir -p "$VD_OUT"
touch "$build/proof/bad-A"
if "$build/join8c-cards.sh"; then exit 1; fi
grep -Fx 'VERDICT B SKIP' "$VD_OUT/summary.txt"
grep -Fx 'SERVE join8b-lanes10-vision' "$VD_OUT/summary.txt"
rm "$build/proof/bad-A"

export VD_OUT="$RUNNER_TEMP/join8c/fail-off"
mkdir -p "$VD_OUT"
touch "$build/proof/bad-off"
if "$build/join8c-cards.sh"; then exit 1; fi
grep -F 'VERDICT A PASS' "$VD_OUT/summary.txt"
grep -F 'VERDICT B OFF FAIL LaneGolf: wrong answer' "$VD_OUT/summary.txt"
grep -Fx 'VERDICT B ON SKIP' "$VD_OUT/summary.txt"
grep -Fx 'SERVE join8b-lanes10-vision' "$VD_OUT/summary.txt"
rm "$build/proof/bad-off"

export VD_OUT="$RUNNER_TEMP/join8c/lost-ring"
mkdir -p "$VD_OUT"
touch "$build/proof/lost-ring"
if "$build/join8c-cards.sh"; then exit 1; fi
grep -Fx 'VERDICT B OFF PASS solo and mixed pictures with drafts off' "$VD_OUT/summary.txt"
grep -F 'VERDICT B FAIL on/tool-restored: candidate: ERR DSpark: ring changed across picture restore' "$VD_OUT/summary.txt"
grep -Fx 'SERVE join8c-vision-gate3 FNX_DS41_VISION_DRAFTS=0' "$VD_OUT/summary.txt"
rm "$build/proof/lost-ring"

export VD_OUT="$RUNNER_TEMP/join8c/wide-control"
mkdir -p "$VD_OUT"
touch "$build/proof/wide-control"
rc=0
"$build/join8c-cards.sh" || rc=$?
[[ $rc == 2 ]]
grep -Fx 'VERDICT B OFF PASS solo and mixed pictures with drafts off' "$VD_OUT/summary.txt"
grep -F 'VERDICT B OPEN text control row 150: target gap 0.11 exceeds the 0.10-logit cap' "$VD_OUT/summary.txt"
grep -Fx 'VERDICT B ON SKIP' "$VD_OUT/summary.txt"
grep -Fx 'SERVE join8c-vision-gate3 FNX_DS41_VISION_DRAFTS=0' "$VD_OUT/summary.txt"
! grep -Fx 'VERDICT B PASS' "$VD_OUT/summary.txt"
rm "$build/proof/wide-control"

export VD_OUT="$RUNNER_TEMP/join8c/bad-checksum"
mkdir -p "$VD_OUT"
printf 'SERVE join8c-vision-gate3 FNX_DS41_VISION_DRAFTS=1\n' > "$VD_OUT/summary.txt"
printf '# candidate binary changed\n' >> "$build/bin/sfnx"
if "$build/join8c-cards.sh"; then exit 1; fi
grep -Fx 'VERDICT A FAIL candidate bundle checksum' "$VD_OUT/summary.txt"
grep -Fx 'SERVE join8b-lanes10-vision' "$VD_OUT/summary.txt"
[[ $(grep -c '^SERVE ' "$VD_OUT/summary.txt") == 1 && ! -e "$VD_OUT/running.wire" ]]
