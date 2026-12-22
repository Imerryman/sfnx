# Hours of mixed agent traffic on one load (soak.py): cancels, long reads beside other sessions, conversations saved and brought back, and what the
# box's memory does meanwhile. HOURS (3); give hold.sh as much and ten minutes more. It has the K/V room the service is to have.
source /out/lib.sh
fast_serve
unset FNX_CPU_POOL_MIX   # not proven yet
export FNX_DS41_SERVER_PIPE=${PIPE:-1} SERVE_LIMIT=1000
H=${HOURS:-3}; [[ -n ${REHEARSAL:-} ]] && H=0.012
python3 /bench/served_steps.py soak "$(python3 -c "print(int(3600 * $H + 900))"):python3 /bench/soak.py --hours $H --seed ${SEED:-1}"
say "soak rc=$?"
