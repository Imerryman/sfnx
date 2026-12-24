#!/usr/bin/env bash
# fixed_plan.sh SET N (on the host, behind the parent's recording, fixed_run.sh record SET ...): the script goes to round2/scripts/SET, which only the referee's client sees, its replies to round2/replies/SET, the one folder the engine's container gets of it, and the referee's manifest for N equal loads of the
# parent to round2/cal-SET/, their numbers into loads.txt there. The parent's settings and config keys: round2/parent.set, round2/parent.cfg. It never writes over an older plan.
cd ~/sfnx-test/ds41-bench || exit; s=$1 n=$2 to=round2/cal-$1; r=$(ls -td runs/*-rec-"$1" | head -1); c=round2/clients/$(basename "$r")
[[ $(cat "$r/rc") == 0 ]] || { echo "the recording $r ended with $(cat "$r/rc")"; exit 1; }
grep -qE "fixed replies written: .*cancelled: 0" "$r"/script.engine.log || { echo "a reply was cancelled, or the engine doesn't say: no use as a script"; exit 1; }
[[ ! -e $to && ! -e round2/scripts/$s && ! -e round2/replies/$s ]] || { echo "there is a plan for $s already: another name, please"; exit 1; }
mkdir -p "$to" "round2/scripts/$s" "round2/replies/$s"; cp "$c/script.json" "round2/scripts/$s/"; cp "$r/replies.txt" "round2/replies/$s/"; source b16/cards8.env
python3 - "$s" "$n" "$(cat fixed.build)" "$CARDS" "$(cat round2/parent.set) FNX_REPLIES_CONFIRM=1" "$PWD" "$(realpath "$r")" "$(cat round2/parent.cfg)" > "$to/plan.json" <<'P'
import json, sys
s, n, build, cards, settings, at, run, keys = sys.argv[1:]
print(json.dumps(dict(kind="calibration", sets={s: dict(run=run, script=f"{at}/round2/scripts/{s}/script.json", replies=f"{at}/round2/replies/{s}/replies.txt")}, decides=s, client=f"{at}/round2/bench", cards=cards, builds=dict(parent=dict(path=build, set=settings, config={k: json.loads(v) for k, v in (x.split("=", 1) for x in keys.split())})), loads=int(n)), indent=1))
P
python3 -B serve/script_score.py plan "$to/plan.json" "$to/manifest.json" | tee "$to/loads.txt"; exit "${PIPESTATUS[0]}"
