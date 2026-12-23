# DeepSeek on the cards: the test bench

Clients of a running server, so that a build, a setting or another model is compared by the same requests. They live in `serve/ds41/` beside the
scripts of [ds41-gpu-test-plan.md](ds41-gpu-test-plan.md) and run under the same `hold.sh`: one lock, a time limit, 81 C, 10 GiB of memory, no network.

| Work script | Minutes, with a load of 5 | What it answers |
|---|---|---|
| `std_agents.sh` | 22 | how fast one, two and three coding agents get on at 133,000 tokens, and an agent that starts three or five others |
| `candidate.sh` | 30 | DeepSeek with the settings it would serve with: the benchmark, then the two captured sessions with whole replies |
| `replay.sh` | 12 | the same for two captured sessions, with the pauses and lengths they had; with `FREE=4000` replies end where the model ends them |
| `ab_agents.sh` | 9 an arm | two agents with and without the switches that let streams go on beside a read |
| `beside.sh` | 9 | what a short read and a writer cost each other |
| `provoke.sh` | 18 | whether the server survives a read that was stopped, parked, or finds the page store full |
| `card_checks.sh` | 35 | what only the cards can show of the second review round's fixes: a verdict a case, and the run fails when one did |
| `soak.sh` | hours | whether it is still the same server after hours of mixed traffic |
| `polyglot.sh`, `polyglot_qwen.sh` with `polyglot_side.sh` beside them | 7-8 hours for all 225 | how well it codes, on the exercises other models did here |
| `first_hour8.sh` | 60 | eight cards: the cards themselves, the kernels, the cuts by the seconds of a whole agent turn, then the server as it would serve |

## The standard agent benchmark

`agent_set.py` makes the conversations once; every run that is to be compared uses that set, whose checksum each result names. Three sessions share a
system prompt and nothing else. The model's own replies go into the history, thinking included, and its tool calls are answered from a snapshot of
this repository, 130 to 1,500 tokens at a time as often as two captured sessions had them (median 560), so the turns stay short and the replies differ.
Sets made before 2026-12-23 answered with about 190 every time. Temperature 0.6, top_p 0.95, thinking at `high`.

Read the lines in this order:

1. **turn of 100 tokens**: the first word and the speed at their medians. It does not hang on how much a run happened to write.
2. **work**: two or three agents together against each alone. 1.0 means that they get no more done than one after the other would.
3. **longest pause** and **9 in 10 within**: what a user notices.
4. **mean: waits+reads+writes**, and what of a turn lay beside another's read. Totals mislead: a run in which the model happens to write little spends more of
   its time reading, and makes fewer tokens a second with nothing slower. The seconds of a whole turn say where they went.

`agent_table.py RUN...` sets runs beside each other, with what the cards did meanwhile. With `FNX_DS41_BUSY=1` the engine's own counters are in it.

**A second run needs a second load.** Experts move towards what a session asks for, so the same conversations are faster the second time.

**Beside a long read** (`beside`): what the others get while one session's 133,000 tokens are read. The front end lets a long read give way to a shorter
request, but reckons by whole conversations unless the server's config has `"giveway_new_tokens": true`. Without it a turn of 200 new tokens waits for the
whole read: 69 s on six cards.

**What a difference has to be.** One agent alone repeats to within 1% from load to load. Several together do not: they answer differently each time, and
their total hangs on how long the replies happen to be. Two agents made 58, 56 and 46 tok/s on three loads of builds that are equally fast alone; the
first two runs had replies of 1,000 tokens in them, the third none over 125. So a difference under 20% between single runs of several agents says
nothing. Run both sides twice, turn about.

## Polyglot

Aider's 225 exercises in the image of the recorded Qwen runs, diff edits, two tries. `polyglot_worker.py` takes them in a fixed order whose every stretch has
the languages in the whole set's shares, so an early read is a fair sample. Its container shares the engine's network, which is loopback and nothing
else, and has one of the two cores the CPU pool leaves free; two test runs at most go on at a time, however many exercises are open.

- **Each model at its own card's sampling**, named in `model-settings.yml`: DeepSeek 1.0 and top_p 1.0, Qwen 1.0, 0.95 and top_k 20. 32,768 tokens a reply; the front end
  keeps a quarter of that for the answer. Look at a real request (`/api/requests` on the server) once before a run counts.
- **A broken-off exercise**, by a crash or by giving the cards up, begins again from its first try, counts once and says so (`broken_off` in `RUN.done.jsonl`). `RUN.open.json`:
  what is open now, and since when.
- **Several runs on one load:** `POLY_RUNS="qwen-high:high: qwen-medium:medium:80"`, each a name, an effort and, if not all, how many of the order. Qwen: `polyglot_qwen.sh`.
- `polyglot_read.py RUN NAME=DIR` compares the exercises done so far with other runs of the same ones; `--table NAME=DIR ...` sets any number beside each other.
- **More streams do not make it faster on six cards:** two exercises at a time write about 60 tokens a second together, four and six no more.

Two exercises cannot be passed in this image by anybody (`javascript/affine-cipher` and `resistor-color-trio`: their tests call a function that its Jest
no longer has), so 223 is the ceiling.

## Running

```sh
export BASE=~/sfnx-test/ds41-bench LOCK=~/sfnx-test/gpu-test.lock      # BASE/bench: the clients, agent/, long/, site/, replay/ (private), rehearsed/
flock -w 7200 $LOCK serve/ds41/hold.sh std BUILD 2400 serve/ds41/std_agents.sh LABEL=std PIPE=1
serve/ds41/background.sh $BASE/queue.txt                               # or a list of runs, each only when nobody else wants the cards
```

- `SET="NAME=VALUE ..."`: settings of a run in place of those `fast_serve` makes; other variables on the command line only add to them.
- `FNX_DS41_ROUTE_LOG=/out/routes.txt`: which experts every window picked, numbers only, about 12 MB a minute. Not in a run whose speed is quoted.
- `YIELD=1`: the run stops between two cases when somebody waits for the lock. `background.sh` sets it, and never waits for the lock itself.
- `SIDE=script`: something beside the run on the box itself; `polyglot_side.sh` is one. With `GO=1` it starts once the run writes `/out/go`.
- A script needs a rehearsal against the stand-in engine first: `rehearse_ci.sh TREE BENCH WORK.sh...`. Its stamp covers the script and the clients it
  uses, and nothing else in `BASE/bench`.
- Captured sessions stay on the box. `replay_agents.py` writes figures and never text.
- `read_sense.py` rebuilds a finished run's conversations and looks whether every reply fits what had just been read: valid calls, files that exist, the
  line number at which a read goes on. It finds text that a read lost or garbled, not one that is slightly off.
- `cut_replies.py` asks a running server what it reads again after a reply that was cut short, by where the reply ended and how it was sent back.
