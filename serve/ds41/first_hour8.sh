#!/usr/bin/env bash
# Eight-card acceptance and first-load checks. BASE and LOCK select the bench and its shared card lock.
#   first_hour8.sh cards
#   first_hour8.sh accept ACCEPT_BINARY  (bring a separate card acceptance program)
#   first_hour8.sh kernels BUILD [NAME=VALUE ...]
#   first_hour8.sh load BUILD [CUT [NAME=VALUE ...]]
#   first_hour8.sh placement BUILD CUT [START ...]
#   first_hour8.sh poly BUILD CUT [NAME=VALUE ...]
set -uo pipefail
: "${BASE:=$HOME/sfnx-test/ds41-bench}" "${LOCK:=$HOME/sfnx-test/gpu-test.lock}" "${IMAGE:=sfnx-run:cuda12.9.1}"
: "${KNOWN:=}"
here=$(dirname "$(realpath "$0")") bad=0
: "${POOL:=786432}"
no() { echo "NOT AS IT SHOULD BE: $*"; bad=1; }
q() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits "${@:2}"; }

cards() {
    mkdir -p "$BASE" || return
    local rows node i=0; declare -A big small
    rows=$(q index,name,uuid,pci.bus_id,memory.total,memory.used,ecc.mode.current,ecc.errors.uncorrected.aggregate.total,ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.volatile.total,retired_pages.pending,pcie.link.gen.max,pcie.link.width.current,temperature.gpu)
    echo "$rows"; [[ $(wc -l <<< "$rows") == 8 ]] || no "$(wc -l <<< "$rows") cards, not eight"
    local idx name uuid bus mem used ecc unc uncv corv pend gen width temp bar
    declare -A of; new=''
    while IFS=', ' read -r idx name uuid bus mem used ecc unc uncv corv pend gen width temp; do
        node=$(cat "/sys/bus/pci/devices/0000:${bus#*:}/numa_node" 2>/dev/null || cat "/sys/bus/pci/devices/$(tr A-F a-f <<< "${bus#0000}")/numa_node"); of[$idx]=$node
        [[ $name == *V100-PCIE* ]] || no "card $idx at $bus is a $name"
        case $mem in 32768) big[$node]+="$uuid ";; 16384) small[$node]+="$uuid ";; *) no "card $idx has $mem MiB";; esac
        bar=$(nvidia-smi -q -d MEMORY -i "$uuid" | awk '/BAR1/ {b=1} b && /Total/ {print $3; exit}'); (( ${bar:-0} >= mem )) || no "card $idx: BAR1 shows $bar of its $mem MiB: no peer writes to the rest"
        [[ $ecc == Enabled ]] || no "card $idx: ECC $ecc"
        [[ $unc == 0 && $uncv == 0 && $pend == No ]] || no "card $idx: uncorrected errors $unc ($uncv since the start), pages to retire: $pend"
        [[ $corv == 0 ]] || echo "note: card $idx has corrected $corv errors since the start"
        [[ $gen == 3 && $width == 16 ]] || no "card $idx: gen $gen x$width"
        [[ $used == 0 ]] || no "card $idx is in use: $used MiB"
        (( temp <= 60 )) || no "card $idx idles at $temp C"
        [[ " $KNOWN " == *" ${uuid%%-*}-$(cut -d- -f2 <<< "$uuid") "* ]] || new+="$uuid "
    done < <(sed 's/Tesla //' <<< "$rows")
    for node in 0 1; do [[ $(wc -w <<< "${big[$node]:-}") == 2 && $(wc -w <<< "${small[$node]:-}") == 2 ]] || no "socket $node has $(wc -w <<< "${big[$node]:-}") of 32 GB and $(wc -w <<< "${small[$node]:-}") of 16"; done
    for way in r w; do
        while read -r g rest; do
            i=0; for s in $rest; do [[ $s == OK || $s == X || ${of[${g#GPU}]:-a} != "${of[$i]:-b}" ]] || no "$g to GPU$i, $way: $s"; i=$((i + 1)); done
        done < <(nvidia-smi topo -p2p $way | sed 's/\x1b\[[0-9;]*m//g' | awk '$1 ~ /^GPU[0-9]+$/ && $2 !~ /^GPU/')
    done
    echo "new: ${new:-none}"; (( bad )) && return 1
    local list="${big[0]}${small[0]}${big[1]}${small[1]}"
    printf 'CARDS=%s\nNEW="%s"\n' "$(tr ' ' , <<< "${list% }")" "${new% }" | tee "$BASE/cards8.env"
}

accept() {   # under the lock, a card at a time (a card that fails is named, the others are still tested), then the second socket's four as peers
    local u all
    source "$BASE/cards8.env" || return
    mkdir -p "$BASE/runs/accept" && cp "$1" "$BASE/runs/accept/accept" || return
    one() {   # one NAME UUID,... ARG...: a line of what it found
        local name=$1 u=$2 dev=(); shift 2
        for x in ${u//,/ }; do dev+=(--device "nvidia.com/gpu=$x"); done
        timeout 240 docker run --rm --pull=never --runtime runc --network none --user "$(id -u):$(id -g)" --memory 4g "${dev[@]}" -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES="$u" -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
            -v "$BASE/runs/accept:/a:ro" --entrypoint /a/accept "${ACCEPT_IMAGE:-nvidia/cuda:12.9.1-devel-ubuntu24.04}" "$@" > "$BASE/runs/accept/$name.log" 2>&1 && grep -q ALL_PASS "$BASE/runs/accept/$name.log" \
            && echo "$name: right; $(grep -hoE 'patterns_checked=\S+|(H2D|D2H) GBps=\S+|effective_TFLOPS=\S+|GBps=\S+' "$BASE/runs/accept/$name.log" | tr '\n' ' ')" || no "$name: $(tail -2 "$BASE/runs/accept/$name.log" | tr '\n' ' ')"
    }
    for u in $NEW; do
        one "$u" "$u"
        (( $(q temperature.gpu -i "$u") < 81 )) || { no "$u at 81 C"; return 1; }
        [[ $(q ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.volatile.total,retired_pages.pending -i "$u") == "0, 0, No" ]] || no "$u counts errors after it"
    done
    all=$(cut -d, -f5-8 <<< "$CARDS"); one peers-socket1 "$all" peer
    return $bad
}

held() {
    local name=$1 build=$2 limit=$3 work=$4 cut=$5
    shift 5
    source "$BASE/cards8.env" || return
    export BASE LOCK CARDS MODELS IMAGE
    flock -w 7200 "$LOCK" "$here/hold.sh" "$name" "$build" "$limit" "$here/$work"         "FNX_STAGES=0-3:0-$cut,4-7:$cut-40" FNX_DSPARK_DEVICE=4 "$@"
}

case ${1:-} in
    cards) cards;;
    accept)
        if [[ ! -f ${2:-} || ! -x $2 ]]; then
            echo "first_hour8: pass an executable card acceptance program to accept. This is supplied separately from sFNX." >&2
            exit 2
        fi
        export BASE LOCK IMAGE KNOWN
        if [[ ${LOCKED:-} ]]; then accept "$2"; else LOCKED=1 flock -w 7200 "$LOCK" "$0" "$@"; fi;;
    kernels) held kernels8 "${2:?build}" 600 card_tests.sh 20 "${@:3}";;
    load) held load8 "${2:?build}" 1200 load8.sh "${3:-20}" "${@:4}";;
    placement)
        build=${2:?build} cut=${3:?cut}; shift 3
        (( $# )) || set -- today half half today
        runs=()
        for start in "$@"; do
            held "placement-$start" "$build" 600 placement8.sh "$cut" "START=$start" "POOL=$POOL" || exit
            runs+=("$(ls -td "$BASE"/runs/*-placement-"$start" | head -1)")
        done
        python3 "$here/placement_table.py" "${runs[@]}";;
    poly)
        export POLY_RUNS="${POLY_RUNS:-ds41:high:}" WORKERS="${WORKERS:-2}" MINUTES="${MINUTES:-120}"
        SIDE="$here/polyglot_side.sh" held poly-8 "${2:?build}" "$((60 * MINUTES + 2700))" polyglot.sh "${3:?cut}"             "STEP_LIMIT=$((60 * MINUTES + 1800))" "POOL=$POOL" "${@:4}";;
    *) sed -n '2,8p' "$0"; exit 2;;
esac
