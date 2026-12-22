# Through front/server.py on loopback, one load an arm, in both orders. The 27 graded cases (15 one at a time, two bursts of six), 18
# extended ones, the prompts nobody tuned on. An arm: old, table (docs/ds41-speed.md's first), new, or new-NAME with MORE_NAME="FNX_X=1 ..."
# on top. 42 minutes.
# Grade the answers off this box, in a container without a network: they are generated code.
source /out/lib.sh
export MODEL FNX_DS41_SERVER_PAIR=1 FNX_DS41_SERVER_PROMPT_PAIRS=1 FNX_DS41_ADMIT_STRIDE=1 FNX_DS41_ADMIT_OVERLAP=0 FNX_DS41_LOAD_THREADS=24
arm() {   # arm KIND LABEL GROUP...
    local kind=$1 label=$2 t0=$SECONDS; shift 2
    (
        case $kind in
            old) ;;
            table) table_serve;;
            new*) fast_engine; fast_load; m=MORE_${kind#new-}; export ${!m:-_=};;
            *) echo "no such arm: $kind"; exit 9;;
        esac
        env | grep "^FNX_" | sort > "/out/$label.env"; exec python3 /bench/serve_ab.py "$label" "$@"
    ) > "/out/$label.out" 2>&1
    say "$label rc=$? $((SECONDS - t0)) s"
}
A=${A:-old} B=${B:-new}
arm "$A" a serial burst scale1 scale3 scale6 held
arm "$B" b serial burst scale1 scale3 scale6 held
arm "$B" b2 serial burst held
arm "$A" a2 serial burst
