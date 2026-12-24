#!/usr/bin/env bash
# The first hour of eight cards, on the box itself, a step at a time; a step that finds something wrong ends it there.
#
#   first_hour8.sh cards                                   what is in the slots, read fresh: writes BASE/cards8.env (CARDS, NEW)
#   first_hour8.sh accept ACCEPT                           each new card alone: its memory under 80 patterns, its bus both ways, 30 s of fp16 products;
#                                                          then the second socket's four copying to each other (4 min)
#   first_hour8.sh kernels BUILD8                          every kernel test, the ring sums on both sockets' four (2 min)
#   first_hour8.sh load BUILD8 CUT                         the server: two questions (8 min)
#   first_hour8.sh cuts BUILD8 [CUT...]                    20, 22, 22, 20, a load each, with the profile FROM: two and three agents at work for five minutes each, a long read alone and one beside two agents, the
#                                                          experts on the cards, free memory (17 min a load). Turns an hour at equal work decide: another cut than 20 has to bring 3%
#                                                          and more than two loads of one cut differ by, and nothing else may get clearly worse (first word, long reads, free memory). EXTRA="VAR=... ...": more settings
#   first_hour8.sh turns BUILD8 CUT [VAR=...]              those turns with another setting: FNX_DS41_ADAPT_BACKED=100, once the box has 202 GB for it (10 min)
#   first_hour8.sh writers BUILD8 CUT [VAR=...]            only writing, one and two, with the phase counters: the planner's prices for this cut (row_prices.py, 10 min)
#   first_hour8.sh candidate BUILD8 CUT [VAR=...]          the server as it would serve: every phase, then the captured sessions with whole replies (30 min)
#   first_hour8.sh arms BUILD8 CUT [VAR=...]               does the served profile beat the plain engine? Plain (no slots for a lone one, no sharing, the old give-way rule), then the
#                                                          profile with reads of 256 tokens and more sharing the cards with writers, then of 1,024 and more; plain again if that does not
#                                                          decide it. Short reads beside one writer and two, two agents, two beside a long read, three (15 min each). Turns an hour at
#                                                          equal work, with two and three agents, decide (agent_arms.py): a profile that does not beat plain is not served
#   first_hour8.sh arm PROFILE BUILD8 CUT [VAR=...]        one more of them (PHASES="open-a open-b beside": only what a long read does to two others, 8 min): quick is plain with the next window before the drafts, faster drafts and fetching ahead, and nothing of the sharing
#   first_hour8.sh room BUILD8 CUT [VAR=...]               room for six long conversations (983,040 positions): four agents at 133,000 tokens, five and six, each two and a half
#                                                          minutes at once (SECS=): turns an hour at equal work and the stages' shares, beside two and three from the arms; and
#                                                          what the engine says about its pages: the fewest free, who was parked, paused or waited for one (18 min)
#   first_hour8.sh placement BUILD8 CUT [START...]         placement8.sh, a load a start: today, half, half, today (8 min each); after two it says what they differ by. Under 1% in every kind
#                                                          of text: that is enough
#   first_hour8.sh script PROFILE BUILD8 CUT [VAR=...]     agents that play a recorded script (a lab build with fixed replies): the engine in its container (fixed_serve.sh), the referee's client in another (fixed_side.sh, CLIENT=)
#   first_hour8.sh serve BUILD8 CUT [VAR=...]              the served profile on this box's 127.0.0.1:8097 for somebody else's clients (relay.py), the recorder beside it without texts, 90 minutes or until runs/TIME-serve8/enough
#                                                          is there; MINUTES=
#   first_hour8.sh poly BUILD8 CUT [VAR=...]               Polyglot runs with the served profile, POLY_RUNS="ds41-low:low:80" (polyglot_side.sh says what else), WORKERS=2, MINUTES=120 until no
#                                                          new exercise begins
#   first_hour8.sh soak BUILD8 CUT [VAR=...]               HOURS= (3) of mixed traffic with the served profile (soak.sh); it gives the cards up when somebody waits for them
#   first_hour8.sh picks BUILD8 CUT                        the experts one and two agents and the captured sessions pick, for a better placement (20 min; its speed does not count)
#
# CARDS_N=6: the later steps (turns, arms, room with ROOM=positions, candidate, serve, poly) on the six cards of before, cut 27, the drafter on card 0.
# cards: eight V100s, on each socket two of 32 GB and two of 16; all of a card's memory behind BAR1, ECC on and nothing counted, no page waiting to
# be retired, x16, nobody on them, 60 C at most; every pair of a socket peers both ways. NEW are the ones KNOWN does not name. ACCEPT: the program of
# the acceptance test of 2026-12-14 (.scratch/v100-acceptance-2026-12-14/accept). BUILD8: a tree built with FNX_NCARD=8, newer than 63551e71 (its bulk
# reads seed the drafter from the wrong buffers on card 4). A cut at 14 is refused: the second stage has no Engram rows for layer 14.
# ADD="FNX_...=VALUE ...": settings beside any profile's own, for a single test (they go into SET, after lib.sh's); AS=NAME: what such an arm's folder is called instead of the profile.
# After the arms: FROM=plain, guard (plain, but a long read gives way to shorter ones), 256 or 1024, and POOL= (983040 once room has passed), for room, candidate, serve and picks.
# FNX_DS41_BULK_BESIDE with the drafter on card 4 needs e498cd9: a draft and a read share a stream there.
set -uo pipefail
: "${BASE:=$HOME/sfnx-test/ds41-bench}" "${LOCK:=$HOME/sfnx-test/gpu-test.lock}" "${IMAGE:=sfnx-run:cuda12.9.1}"
: "${KNOWN:=GPU-43f1e0fb GPU-0b2d9c3f GPU-4c8e6579 GPU-178008ec GPU-61006ddf GPU-ec250723}"
here=$(dirname "$(realpath "$0")") bad=0 N=${CARDS_N:-8}; [[ $N == 6 || $N == 8 ]] || { echo "CARDS_N: 6 or 8"; exit 2; }
: "${POOL:=$(( N == 8 ? 786432 : 524288 ))}"
no() { echo "NOT AS IT SHOULD BE: $*"; bad=1; }
q() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits "${@:2}"; }

cards() {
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
    source "$BASE/cards8.env"; mkdir -p "$BASE/runs/accept"; cp "$1" "$BASE/runs/accept/accept"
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

held() {   # held NAME BUILD LIMIT WORK.sh CUT VAR=...      the drafter on card 4, the second stage's first: no window runs beside it there
    export BASE; if (( N == 8 )); then source "$BASE/cards8.env"; export CARDS; fi   # (six: hold.sh knows them)
    [[ $4 == std_agents.sh || $4 == candidate.sh ]] && ! grep -q '"giveway_new_tokens": *true' "$2/serve/sfnx-ds41.json" && echo "note: this build's serve/sfnx-ds41.json has no giveway_new_tokens: a turn waits for the whole of another session's long read"
    local rc r v ph='' ar='' said
    for v in "${@:6}"; do case $v in PHASES=*) ph=${v#PHASES=};; ARGS=*) ar=${v#ARGS=};; esac; done   # the client itself says whether it knows them, before the cards are taken: nobody answers on port 9
    if [[ -n $ph && -f $BASE/bench/agent_bench.py ]]; then
        said=$(PYTHONDONTWRITEBYTECODE=1 python3 "$BASE/bench/agent_bench.py" --url http://127.0.0.1:9 --out "$(mktemp -d)" $ar $ph 2>&1)   # (it always ends with an error: the right one is that nobody is there)
        [[ $said == *"Connection refused"* ]] || { echo "nothing started, the client refuses: $(tail -1 <<< "$said")"; return 2; }
    fi
    flock -w 7200 "$LOCK" "$here/hold.sh" "$1" "$2" "$3" "$here/$4" "FNX_STAGES=0-3:0-$5,4-$((N - 1)):$5-40" "FNX_DSPARK_DEVICE=${DRAFTER:-$(( N == 8 ? 4 : 0 ))}" "${@:6}"; rc=$?
    r=$(newest "$1" 1)   # how quiet the box's memory was, beside every result (memwatch.py keeps the record)
    [[ -d $r ]] && { echo "vm.compaction_proactiveness $(cat /proc/sys/vm/compaction_proactiveness) at the end; $(python3 "$here/memsum.py" "$r" 2>&1 | tail -1)"; python3 "$here/phasemem.py" "$r" 2>&1 | tail -1; } | tee "$r/memory.txt"   # (every load is noisy: what counts is the phases)
    return $rc
}

served="FNX_DS41_BUSY=1 FNX_BATCH_TRACE=1 FNX_DS41_SERVER_SLOTS=1 FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1" fast="FNX_DS41_DRAFT_FAST=2 FNX_DS41_BULK_SHARED=2048"
short="FNX_DS41_BULK_QUICK=7 FNX_DS41_BULK_CPU_US=141,65,22.5"   # how short reads weigh copying an expert against computing it: the served profile's since 12-23
profile() {   # profile FROM -> how: a run's settings, set: what goes into SET, clean: what candidate.sh needs. FROM: what the arms found
    case $1 in
        plain) how=("CFG=giveway_new_tokens=false giveway_times=2" FNX_DS41_BUSY=1 FNX_BATCH_TRACE=1) set='' clean=(PLAIN=1 "${how[@]}");;   # as in the run of 2026-12-23 00:17 (std-b65)
        guard) how=(FNX_DS41_BUSY=1 FNX_BATCH_TRACE=1) set='' clean=(PLAIN=1 "${how[@]}");;                                                    # plain, but a long read gives way to shorter ones
        quick) how=("CFG=giveway_new_tokens=false giveway_times=2" FNX_DS41_BUSY=1 FNX_BATCH_TRACE=1 FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1) set=FNX_DS41_DRAFT_FAST=2 clean=(PLAIN=1 "${how[@]}" "SET=$set");;   # plain, and only what makes a window's and a draft's own way shorter: nothing about sharing
        quickguard) how=(FNX_DS41_BUSY=1 FNX_BATCH_TRACE=1 FNX_DS41_FETCH=1 FNX_DS41_NEXT_FIRST=1) set=FNX_DS41_DRAFT_FAST=2 clean=(PLAIN=1 "${how[@]}" "SET=$set");;   # quick, and a long read gives way to shorter ones (the build's own config)
        [0-9]*) how=($served FNX_DS41_BULK_BESIDE=8 "FNX_DS41_BULK_BESIDE_FROM=$1" $short) set=$fast clean=(FNX_BATCH_TRACE=1 "FNX_DS41_BULK_BESIDE_FROM=$1" $short);;
        kernels) profile 256; set="$fast FNX_DS41_RING=3 FNX_DS41_WINDOW_FAST=1" clean+=("SET=$set");;   # 256 with the approved kernel set (#48), on a build that lets it in
        package) profile kernels; set+=" $(printf 'FNX_DS41_%s=1 ' WITNESS_APART SHARED_PLANES LOADS_FIRST WEIGHTS_ONCE SHARE_ONE LEAN_ATTENTION DRAFT_AHEAD)"; clean+=("SET=$set");;   # and the kernels agent's second package
        *) echo "a profile is plain, guard, quick, quickguard, kernels, package, or the least tokens of a read that shares the cards (256, 1024): not '$1'"; exit 2;;
    esac
    [[ -z ${ADD:-} || ${FUNCNAME[1]} == profile ]] || { set="${set:+$set }$ADD"; clean+=("SET=$set"); }   # ADD="NAME=VALUE ...": a setting more, for a single test
}
turns() {   # turns BUILD CUT [VAR=...]
    profile 1024
    held "turns$N-$2" "$1" 1500 std_agents.sh "$2" "LABEL=cut$2" "PHASES=open-a one-a open-b returns1 two" "ARGS=--turns 25" POOL="$POOL" "${how[@]}" "SET=$set" "${@:3}"
}

judge() { (cd "$here" && PYTHONDONTWRITEBYTECODE=1 python3 agent_arms.py "$@"); }   # LABEL=RUN[,RUN]...: turns an hour at equal work against the first; 7: not decided
beside() { (cd "$here" && PYTHONDONTWRITEBYTECODE=1 python3 agent_table.py "$@"); }
fair() { (cd "$here" && PYTHONDONTWRITEBYTECODE=1 python3 window_rate.py --arms "$@"); }   # the same question with everybody's reads counted: this one decides (agent_arms.py says why)
facts() { (cd "$here" && PYTHONDONTWRITEBYTECODE=1 python3 run_facts.py "$@"); }   # long reads, experts on the cards, free memory, the cards' use
# shellcheck disable=SC2086   # (a pattern on purpose)
newest() { ls -td "$BASE"/runs/*-$1 2> /dev/null | head -"$2" | tac; }   # the last so many runs of a kind, the oldest first

one_arm() {   # one_arm PROFILE BUILD CUT [VAR=...]
    profile "$1"
    held "arm$N-${AS:-$1}" "$2" 1600 std_agents.sh "$3" "LABEL=$1" "PHASES=${PHASES:-open-a open-b returns1 two beside returns2 three}" "ARGS=--turns 25" POOL="$POOL" "${how[@]}" "SET=$set" "${@:4}"
}
arms() {   # arms BUILD CUT [VAR=...]      (each arm's run is found by its own name: another arm8-* may begin the moment these end)
    local arm p a b
    last() { newest "arm$N-$1" "${2:-1}" | paste -sd,; }
    for arm in plain 256 1024; do one_arm "$arm" "$@" || return; done
    p=$(last plain) a=$(last 256) b=$(last 1024); beside "$p" "$a" "$b"
    fair "plain=$p" "256=$a" "1024=$b"; judge "plain=$p" "256=$a" "1024=$b"; (( $? == 7 )) || return 0
    echo "not decided: plain once more"; one_arm plain "$@" || return
    p=$(last plain 2); beside ${p//,/ } "$a" "$b"; fair "plain=$p" "256=$a" "1024=$b"; judge "plain=$p" "256=$a" "1024=$b"; return 0
}

room() {   # room BUILD CUT [VAR=...]; FROM: the profile
    profile "${FROM:-1024}"
    local phases="open-a open-b one-c open-d four open-e five open-f six" pool=983040 r e c load; (( N == 8 )) || { phases="open-a open-b one-c open-d four"; pool=${ROOM:?six cards: how many positions}; }
    held "room$N" "$1" 1800 std_agents.sh "$2" LABEL=room "PHASES=$phases" "ARGS=--turns 1 --secs ${SECS:-150}" "POOL=$pool" "${how[@]}" "SET=$set" "${@:3}" || return
    r=$(newest "room$N" 1); e=$r/room.engine.log
    beside "$r"
    c=$(newest "arm$N-${FROM:-1024}" 1); [[ -n $c ]] && load="two=$c@two three=$c@three"   # (the same profile with two and three agents, from the arms)
    echo; echo "Does more load fill the cards?"; load=(${load:-} "four=$r@four"); (( N == 8 )) && load+=("five=$r@five" "six=$r@six"); judge --phases load "${load[@]}"; fair --phases load "${load[@]}"
    echo "pages of 512: $(grep -oE 'K/V pool \([a-z0-9]+\) [0-9]+ positions free' "$e" | head -1) after the load; fewest free where it says so: $(grep -oE '[0-9]+ pages free' "$e" | sort -n | head -1 || true)"
    echo "parked because the pool was short: $(grep -c 'K/V pool short .* parked' "$e"); paused because it was full: $(grep -c 'K/V pool full' "$e"); waits for a page: $(grep -c 'waits for a page' "$e"); parked because a lane was wanted: $(grep -c 'conversation cache: parked' "$e"); admissions refused: $(grep -c 'the engine refused slot' "$r/room.server.log")"
}

placement() {   # placement BUILD CUT [START...]
    local s n=0 runs=()
    for s in "${@:3}" $( (( $# > 2 )) || echo today half half today ); do
        held "placement-$s" "$1" 600 placement8.sh "$2" "START=$s" || return
        runs+=("$(ls -td "$BASE"/runs/*-placement-"$s" | head -1)"); n=$((n + 1))
        (( n % 2 == 0 )) && python3 "$BASE/bench/placement_table.py" "${runs[@]}"
        (( n == 2 && $# < 3 )) && { echo "under 1% in every kind of text? then stop here (Ctrl-C within 20 s)"; sleep 20; }
    done; return 0
}

case ${1:-} in
    cards) cards;;
    accept) export BASE LOCK IMAGE KNOWN; [[ ${LOCKED:-} ]] && accept "$2" || LOCKED=1 flock -w 7200 "$LOCK" "$0" accept "$2";;
    kernels) held kernels8 "$2" 400 kernels.sh 23;;
    load) held load8 "$2" 900 load8.sh "${3:-22}" "${@:4}";;
    cuts) list=("${@:3}"); (( ${#list[@]} )) || list=(20 22 22 20)
        profile "${FROM:-1024}"
        for cut in "${list[@]}"; do held "cut$N-$cut" "$2" 1700 std_agents.sh "$cut" "LABEL=cut$cut" "PHASES=open-a open-b two beside three" "ARGS=--turns ${TURNS:-22} --even" POOL="$POOL" "${how[@]}" "SET=$set" ${EXTRA:-} || exit; done
        mapfile -t runs < <(newest "cut$N-*" "${#list[@]}"); beside "${runs[@]}"; facts "${runs[@]}"
        declare -A of; for k in "${!list[@]}"; do of[${list[k]}]+=",${runs[k]}"; done; sides=(); for cut in $(printf '%s\n' "${list[@]}" | awk '!s[$0]++'); do sides+=("cut$cut=${of[$cut]#,}"); done
        judge --phases two,three "${sides[@]}"; fair "${sides[@]}";;
    writers) held "writers8-${AS:-$3}" "$2" 1000 writers8.sh "$3" "${@:4}";;
    turns) turns "${@:2}";;
    candidate) profile "${FROM:-1024}"; held "candidate$N-${3:-22}" "$2" 3000 candidate.sh "${3:-22}" LABEL=eight "POOL=$POOL" "${clean[@]}" "${@:4}";;
    arms) arms "${@:2}";;
    arm) one_arm "${@:2}";;
    room) room "${@:2}";;
    script) profile "$2"   # script PROFILE BUILD CUT [VAR=...]: CLIENT="play --load ID --script /scripts/SET/script.json four six two one" or "record --set ... --lengths real", AS=NAME; BASE: a bench folder with nothing of a script in it; MOUNT: the folder with the one set's replies
        export CLIENT="${CLIENT:?the command of the client}"
        SIDE="$here/fixed_side.sh" YIELD='' held "script$N-${AS:?a name}" "$3" "${LIMIT:-2700}" fixed_serve.sh "$4" LABEL=script POOL="$POOL" "${how[@]}" "SET=$set" "${@:5}";;
    serve) profile "${FROM:-1024}"
        SIDE="$here/serve_side.sh" YIELD='' held "serve$N" "$2" "$((60 * ${MINUTES:-90} + 1500))" polyglot.sh "$3" "STEP_LIMIT=$((60 * ${MINUTES:-90} + 600))" "${how[@]}" "SET=${set:+$set }FNX_DS41_POOL_POSITIONS=$POOL" "${@:4}";;
    poly) profile "${FROM:-1024}"; : "${POLY_RUNS:?which runs: NAME:EFFORT:MOST or NAME:EFFORT::OTHER}"; export POLY_RUNS WORKERS=${WORKERS:-2} RESTARTS=${RESTARTS:-3} MINUTES=${MINUTES:-120}
        SIDE="$here/polyglot_side.sh" YIELD='' held "poly-$N" "$2" "$((60 * MINUTES + 2700))" polyglot.sh "$3" "STEP_LIMIT=$((60 * MINUTES + 1800))" FNX_DS41_ADMISSION_TIMING=1 "${how[@]}" "SET=${set:+$set }FNX_DS41_POOL_POSITIONS=$POOL" "${@:4}";;
    soak) profile "${FROM:-1024}"; YIELD=1 held "soak$N" "$2" "$((3600 * ${HOURS:-3} + 1500))" soak.sh "$3" "HOURS=${HOURS:-3}" "${how[@]}" "SET=${set:+$set }FNX_DS41_POOL_POSITIONS=$POOL" "${@:4}";;
    placement) placement "${@:2}";;
    picks) profile "${FROM:-1024}"; held picks8 "$2" 2400 candidate.sh "${3:-22}" LABEL=picks "POOL=$POOL" "PHASES=open-a one-a open-b one-b two" FNX_DS41_ROUTE_LOG=/out/routes.txt "${clean[@]}" "${@:4}" \
            && bash "$here/squeeze_log.sh" "$(ls -td "$BASE"/runs/*-picks8 | head -1)/routes.txt";;
    *) sed -n '2,/^set -uo/p' "$0" | grep "^#"; exit 2;;
esac
