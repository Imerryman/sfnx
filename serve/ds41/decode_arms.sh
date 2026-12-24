# Several arms of writing on one load, forwards and backwards behind a pass that doesn't count: held texts, greedy, with experts that stay, so every arm with the same bits writes the same tokens in the same windows and can be held
# against the first one window by window. ARMS="FNX_DS41_WARM=3 FNX_DS41_WARM=1 FNX_DS41_WARM=0+FNX_DS41_HINT=0": an arm is settings joined by "+"; what another arm names and this one doesn't goes back to BASE="FNX_DS41_WARM=3 FNX_DS41_HINT=1".
# LANES: the streams, a run each: "1:rust 2:lru,rust 2:lru,rust,review,plan,lru>rust" (groups:texts; what stands behind ">" is read while the others write). SET: settings for the whole load. decode_arms.py says what came of it. Two minutes for the load and about 20 s a pass (arms twice, and one).
source /out/lib.sh
fast_engine; fast_load
unset FNX_CPU_POOL_MIX   # as it is served
A=${ARMS:-} B=${BASE:-} N=${LANES:-1:rust 2:lru,rust 2:lru,rust,review,plan,lru,rust 2:lru,rust,review,plan,lru>rust}
[[ -n ${REHEARSAL:-} ]] && A="FNX_DS41_WARM=3 FNX_DS41_WARM=1 FNX_DS41_WARM=0+FNX_DS41_HINT=0" B="FNX_DS41_WARM=3 FNX_DS41_HINT=1"
read -ra arms <<< "$A"; (( ${#arms[@]} > 1 )) || { say "ARMS=\"FNX_A=1 FNX_A=2 ...\": which arms? rc=2"; exit 2; }
declare -A plain=(); for x in $B; do plain[${x%%=*}]=${x#*=}; done
for x in ${A//+/ }; do [[ -n ${plain[${x%%=*}]+there} ]] || { say "BASE does not say what ${x%%=*} is when an arm leaves it out rc=2"; exit 2; }; done
export FNX_MAX_CTX=262144 FNX_DS41_POOL_POSITIONS=262144 FNX_DS41_ADAPT=0 FNX_BDECODE_IDS=1 FNX_BDECODE_TIMES=1 FNX_DS41_BUSY=1
for x in $B ${SET:-}; do export "${x?}"; done
runs=()
pass() {   # ARM: its settings, what it leaves out as BASE says, and every text once
    local -A now=(); local x k
    for k in "${!plain[@]}"; do now[$k]=${plain[$k]}; done
    for x in ${1//+/ }; do now[${x%%=*}]=${x#*=}; done
    for k in "${!now[@]}"; do runs+=("@$k=${now[$k]}"); done
    for x in $N; do runs+=("@FNX_PIPE_GROUPS=${x%%:*}" "$(sed "s#[^,>][^,>]*#$H/h_&.bin#g" <<< "${x#*:}")"); done
}
pass "${arms[0]}"   # (this one doesn't count: the first run behind a load is slower whatever is set)
for ((i = 0; i < ${#arms[@]}; i++)); do pass "${arms[i]}"; done
for ((i = ${#arms[@]} - 1; i >= 0; i--)); do pass "${arms[i]}"; done
LAB_LIMIT=${LAB_LIMIT:-800} lab arms 192 "${runs[@]}"; rc=$?
python3 /bench/decode_arms.py /out/arms.log "${arms[@]}" >> /out/summary.txt; r2=$?
(( rc == 0 && r2 == 0 ))
