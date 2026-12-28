# A file's load by itself: the plan, then each stage's experts and dense matrices onto its cards, and what lies there against the file (an expert in an
# i-quant whole, of every other matrix the first, middle and last row). No window runs, so the file's types need no kernels yet. MODEL=... for another file
# than UD-Q4_K_XL, FNX_STAGES for other cards than 4+2. 5 minutes for a file that is not in RAM.
source /out/lib.sh
IFS=, read -r -a engram_files <<< "${FNX_DS41_ENGRAM:-}"
for engram_file in "${engram_files[@]}"; do
    case "$engram_file" in
        *.safetensors.index.json)
            echo "load_check.sh: ds41_load_test requires GGUF donors. Use bin/ds41_engram_check --scan INDEX for FP8 tables." >&2
            exit 2
            ;;
    esac
done
export FNX_DS41_LOAD_THREADS=24
IFS=, read -r first second <<< "$FNX_STAGES"   # 0-3:0-20,4-7:20-40
cards() { local c=${1%%:*}; seq -s, "${c%-*}" "${c#*-}"; }
load() { timeout "${LOAD_LIMIT:-420}" bin/ds41_load_test --main "$MODEL" --engram "${engram_files[@]}" --l0 "${first##*-}" "${@:2}" > "/out/$1.txt" 2>&1; }
load plan --plan; say "plan rc=$?"
load stage0 --stage 0 --devices "$(cards "$first")" & a=$!
load stage1 --stage 1 --devices "$(cards "$second")" & b=$!
wait $a; ra=$?; wait $b; rb=$?
say "stage 0 rc=$ra, stage 1 rc=$rb"
grep -h "load seconds\|PASS\|ds41_load_test:" /out/stage0.txt /out/stage1.txt | cut -c1-200 | tee -a /out/summary.txt
exit $((ra | rb))
