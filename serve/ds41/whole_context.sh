# Does the rounding of the sums between the cards pile up over a whole context? A bulk read rounds them to fp16 at every hop (FNX_DS41_BULK_SUM32 unset). read_gate.sh repeats a turn's last read with fp32 sums, behind a
# context that all its arms share. Here two conversations that agents had with the model are read from the first token on, three times each on one load: as it is served; with fp32 sums; and, a change nobody would call a
# fault, as it is served but in chunks of 2,048 rows. 121,000 and 127,000 tokens at once, then on to 180,000 in turns; up to 128 tokens of the model's own reply behind each read. THE RULE stands at the head of
# whole_judge.py. What fp32 costs for a long prompt and for turns comes along. Settings: the env of CONFIG, as the service has it. One load, 23 minutes. Exit code: 0 fp16 is cleared, 1 it is not, 3 void.
source /out/lib.sh
CONFIG=${CONFIG:-serve/sfnx-ds41-8card.json}
eval "$(python3 -c 'import json, shlex, sys; [print(f"export {k}={shlex.quote(v)}") for k, v in json.load(open(sys.argv[1]))["env"].items()]' "$CONFIG")"
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_ADAPT_RESET=1 FNX_TURNS_FORCED=128
unset FNX_DS41_BULK_SUM32
T=/bench/turns/whole
for c in c e; do python3 /bench/whole_cuts.py $T/$c.bin ${FROM:-120000} 4 /out/$c >> /out/summary.txt 2>&1 || { say "VOID: no cuts for $c: rc=3"; exit 3; }; done
sha256sum $T/c.bin $T/e.bin "$CONFIG" >> /out/summary.txt; env | grep -E '^FNX_' | sort > /out/whole.settings.txt
run() { echo "@FNX_TURNS_TABLE=/out/$1_$2.txt turns=$T/$1.bin,/out/$1.cuts,1,-"; }
SUM=@FNX_DS41_BULK_SUM32 ROWS=@FNX_DS41_BULK_ROWS was=$FNX_DS41_BULK_ROWS
# shellcheck disable=SC2046   # (each run is two words)
LAB_LIMIT=${LAB_LIMIT:-1620} lab whole 96 $(run c fp16) $SUM=1 $(run c fp32) $SUM= $ROWS=2048 $(run c chunks) $ROWS=$was $SUM=1 $(run e fp32) $SUM= $(run e fp16) $ROWS=2048 $(run e chunks); ran=$?
python3 /bench/whole_judge.py /out c e > /out/whole.out 2>&1; rc=$?
cat /out/whole.out >> /out/summary.txt
(( ran == 0 )) || { say "VOID: the lab's rc=$ran"; rc=3; }
say "== the whole context: rc=$rc"
exit $rc
