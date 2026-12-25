# Round two's veto on answers, check 2: many streams that write freely at once, with a contestant's settings: do they get each other's words? What is asked and the rule: the engine agent's mixed.py, the copy in /bench that ran on 24 December. Exit code: mixed.py's own, 0 passed, 1 not.
# mixed.py serves the build's own serve/sfnx-ds41-8card.json. Here it runs in a copy of the tree (links) whose config has what the engine of a scored load has: /bench/final/parent.env and parent.cfg, and NAME.set and, where there is one, NAME.cfg over them. NAME=parent: the parent itself. 12 minutes.
source /out/lib.sh
F=/bench/final N=${NAME:?a contestant, or parent} t=/tmp/own
if [[ -n ${REHEARSAL:-} ]]; then   # (no cards there: eight that nvidia-smi would name)
    mkdir -p /tmp/fake; printf '#!/bin/sh\n[ "${1#*memory}" = "$1" ] && M= || M=", 32768, 100, 0"\n' > /tmp/fake/nvidia-smi
    for i in 0 1 2 3 4 5 6 7; do echo "echo \"$i, GPU-0000000$i-0000-4000-8000-000000000000\$M\"" >> /tmp/fake/nvidia-smi; done
    chmod +x /tmp/fake/nvidia-smi; export PATH=/tmp/fake:$PATH
fi
mkdir -p $t/serve; for x in *; do [[ $x == serve ]] || ln -s "$PWD/$x" "$t/$x"; done; for x in serve/*; do [[ $x == serve/sfnx-ds41-8card.json ]] || ln -s "$PWD/$x" "$t/$x"; done
python3 - "$F" "$N" serve/sfnx-ds41-8card.json "$t/serve/sfnx-ds41-8card.json" <<'P' >> /out/summary.txt || { say "VOID: no config: rc=3"; exit 3; }
import json, sys
from pathlib import Path
F, name, src, dest = Path(sys.argv[1]), sys.argv[2], *sys.argv[3:]
cfg = json.loads(Path(src).read_text()); env = cfg["env"]; words = lambda f: dict(x.split("=", 1) for x in f.read_text().split())
parent = dict(l.split("=", 1) for l in (F / "parent.env").read_text().splitlines() if l.startswith("FNX_") and "_REPLIES_" not in l)
own = {} if name == "parent" else words(F / f"{name}.set"); keys = words(F / "parent.cfg") | (words(F / f"{name}.cfg") if name != "parent" and (F / f"{name}.cfg").is_file() else {})
for k in set(env) - set(parent):   # what the build's config has and a scored load's engine doesn't would make it another engine
    if k.startswith("FNX_") and k not in ("FNX_STAGES", "FNX_DSPARK_DEVICE"): print(f"left out of the build's config: {k}={env.pop(k)}")
env.update(parent); env.update(own); cfg.update({k: json.loads(v) for k, v in keys.items()})
Path(dest).write_text(json.dumps(cfg, indent=1)); print(f"{name}: {len(parent)} settings of the parent's engine, {len(own)} of its own: {' '.join(f'{k}={v}' for k, v in own.items()) or '-'}; config keys {json.dumps({k: json.loads(v) for k, v in keys.items()})}")
P
cp "$t/serve/sfnx-ds41-8card.json" /out/own.config.json
cd $t && python3 /bench/mixed.py mixed > /out/mixed.out 2>&1; rc=$?
(( rc )) && tail -n 5 /out/mixed.out | cut -c1-300 >> /out/summary.txt
say "== mixed streams with $N: rc=$rc $SECONDS s"
exit $rc
