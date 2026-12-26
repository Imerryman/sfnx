# Round two's veto on answers, check 2, the part on the cards: many streams that write freely at once, with a contestant's settings: do they get each other's words? What is asked, and the rule: the engine agent's mixed.py, the copy in /bench that passed twice on 24 December. 12 minutes.
# It serves NAME.config.json from the bench’s folder `final`, the whole config with the parent's settings and the contestant's, written and sealed by `fixed_final.py freeze`: mixed.py takes serve/sfnx-ds41-8card.json from the tree it runs in, so it runs in a tree of links with that file in its place. While it runs, what the
# engine really is gets written down as for a scored load: ran.txt (program and checksum), ran.env, ran.args. It is judged outside, by fixed_final.py.
source /out/lib.sh
C=/bench/final/${NAME:?a contestant, or parent}.config.json t=/tmp/own
if [[ -n ${REHEARSAL:-} ]]; then   # (no cards there: eight that nvidia-smi would name)
    mkdir -p /tmp/fake; printf '#!/bin/sh\n[ "${1#*memory}" = "$1" ] && M= || M=", 32768, 100, 0"\n' > /tmp/fake/nvidia-smi
    for i in 0 1 2 3 4 5 6 7; do echo "echo \"$i, GPU-0000000$i-0000-4000-8000-000000000000\$M\"" >> /tmp/fake/nvidia-smi; done
    chmod +x /tmp/fake/nvidia-smi; export PATH=/tmp/fake:$PATH
fi
sha256sum /bench/mixed.py "$C" > /out/inputs.sha256
python3 - "$C" <<'P' > /out/model.txt
import json, os, re, sys
from pathlib import Path
c = json.load(open(sys.argv[1])); e = c["env"]; m = Path(next(a for a in c["args"] if a.endswith(".gguf"))); files = list(m.parent.glob(re.sub(r"-00001-of-\d+\.gguf$", "", m.name) + "-*.gguf")) + [Path(x) for k in ("FNX_DSPARK", "FNX_DS41_ENGRAM", "FNX_EXPERT_ROUTES") for x in e.get(k, "").split(",") if x]
print("\n".join(sorted({f"{f} {(s := os.stat(f)).st_size} {int(s.st_mtime)}" for f in files if f.exists()})))
P
mkdir -p $t/serve; for x in *; do [[ $x == serve ]] || ln -s "$PWD/$x" "$t/$x"; done; for x in serve/*; do [[ $x == serve/sfnx-ds41-8card.json ]] || ln -s "$PWD/$x" "$t/$x"; done; cp "$C" $t/serve/sfnx-ds41-8card.json
seen() {   # (a rehearsal's stand-in runs in python: its program is the script)
    local p f x; for p in /proc/[0-9]*; do
        f=$p/exe x=$(readlink "$p/exe" 2> /dev/null); [[ $x == */python* ]] && { x=$(tr '\0' '\n' < "$p/cmdline" 2> /dev/null | sed -n 2p); f=$x; [[ $x == /* ]] || f=$p/cwd/$x; }
        [[ $x == bin/sfnx || $x == */bin/sfnx ]] && { echo "$(sha256sum < "$f" | cut -c1-64) $x"; tr '\0' '\n' < "$p/environ" | LC_ALL=C sort > /out/ran.env; tr '\0' ' ' < "$p/cmdline" > /out/ran.args; }
    done
}
( for ((i = 0; i < 300; i++)); do x=$(seen 2> /dev/null); [[ $(grep -c . <<< "$x") == 1 ]] && { echo "$x" > /out/ran.txt; exit; }; sleep 1; done ) & watch=$!
(cd $t && python3 /bench/mixed.py mixed) > /out/mixed.out 2>&1; rc=$?
kill $watch 2> /dev/null; (( rc )) && tail -n 5 /out/mixed.out | cut -c1-300 >> /out/summary.txt
say "== check 2, $NAME: mixed.py's rc=$rc (it is judged outside)"
exit $rc
