# Two small things that need the cards but no model, about a minute and a half: the bulk reads' kernels against the host (R17's list of rows among them, to the bit), and whether a cold expert reaches a stage's
# cards sooner when it lies in one run of the RAM (R11). Exit code 0: the kernels are right and both ways to copy were measured. What the copies say is judged by hand: 4% less for an expert is what R11 asks for.
source /out/lib.sh || exit 9
timeout 120 bin/ds41_bulk_test > /out/kernels.log 2>&1; a=$?
say "ds41_bulk_test rc=$a: $(tail -1 /out/kernels.log | cut -c1-200)"
timeout 150 bin/ds41_copy_bench > /out/copies.log 2>&1; b=$?
say "ds41_copy_bench rc=$b"; cat /out/copies.log >> /out/summary.txt
(( a == 0 && b == 0 ))
