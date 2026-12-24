#!/usr/bin/env bash
# fixed_plan.sh SET N (on the host, behind a recording of the parent, first_hour8.sh script with WHAT=record AS=rec-SET): the script and its replies go to b17/bench/scripts/SET, and the referee's manifest for N equal loads of the parent to round2/: their numbers stand in round2/loads-cal-SET.txt
cd ~/sfnx-test/ds41-bench || exit; s=$1 n=$2 r=$(ls -td runs/*-rec-"$1" | head -1); b=$(cat fixed.build)
[[ $(cat "$r/rc") == 0 ]] || { echo "the recording $r ended with $(cat "$r/rc")"; exit 1; }
grep -qE "fixed replies written: .*cancelled: 0" "$r"/*.engine.log || { echo "a reply was cancelled, or the engine doesn't say: no use as a script"; exit 1; }
mkdir -p "b17/bench/scripts/$s" round2; cp "$r/script.json" "$r/replies.txt" "b17/bench/scripts/$s/"; source b16/cards8.env
python3 - "$s" "$n" "$b" "$CARDS" "$(cat best.1224-parent.set) FNX_REPLIES_CONFIRM=1" <<'P'
import json, sys
s, n, b, cards, settings = sys.argv[1:]
json.dump(dict(kind="calibration", sets={s: dict(script=f"../b17/bench/scripts/{s}/script.json", replies=f"../b17/bench/scripts/{s}/replies.txt")}, decides=s, cards=cards, builds=dict(parent=dict(path=b, set=settings)), loads=int(n)), open(f"round2/plan-cal-{s}.json", "w"), indent=1)
P
python3 -B serve/script_score.py plan "round2/plan-cal-$s.json" "round2/manifest-cal-$s.json" > "round2/loads-cal-$s.txt" && cat "round2/loads-cal-$s.txt"
