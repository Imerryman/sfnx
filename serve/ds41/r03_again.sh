# R03 (FNX_DRAFT_EXTRA) once more, to decide it: today's choice and R03 alone, ABBA and BAAB in turn, 48 rounds of four streams that think, 180 recorded words a stream, none twice. Otherwise draft_arms.sh, which it runs. Eight cards, one load, about 25 minutes.
# Exit 0: the load counts; the last line but one says passed (1.50% less time or more) or not. 1: void.
export PLAN=$PWD/serve/ds41/r03/plan.txt ARMS="R03=FNX_DRAFT_EXTRA=1" LAB_LIMIT=${LAB_LIMIT:-1650}
( source "$PWD/serve/ds41/draft_arms.sh" ); rc=$?
source "${OUT:-/out}/lib.sh"
python3 - /out/arms.md <<'PY' | tee -a /out/summary.txt
import re, sys
s = open(sys.argv[1]).read(); m = re.search(r"\| R03 \| [\d.]+ \| ([+-][\d.]+)% \| ([+-][\d.]+) to ([+-][\d.]+) \| ([+-][\d.]+)%", s); t = re.search(r"think4, 4 streams: (\d+) rounds", s)
if not m or not t: print("R03: no figure in the table"); sys.exit()
d, lo, hi, last = map(float, m.groups()); print(f"R03 on {t[1]} rounds of thinking: {d:+.2f}% time (limit -1.50%), 95 in 100 {lo:+.2f} to {hi:+.2f}, half of that {(hi - lo) / 2:.2f} (goal under 0.36); to the last stream's end {last:+.2f}%: {'PASSED' if d <= -1.5 and int(t[1]) >= 48 else 'NOT PASSED' if int(t[1]) >= 48 else 'VOID, fewer than 48 rounds'}")
PY
say "r03_again rc=$rc"
exit $rc
