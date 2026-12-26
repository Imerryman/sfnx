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
| `first_hour8.sh` | 2 to 50 a step, about 4 hours in all | eight cards, step by step: the cards themselves, the kernels, the cut, the served profile against the plain engine, room for six long agents, acceptance |
| `two_models.py`, `turns_equal.py` | - | two models in the same agent benchmark: what the clients saw, and turns an hour as if every turn wrote and read as much |

## The standard agent benchmark

`agent_set.py` makes the conversations once; every run that is to be compared uses that set, whose checksum each result names. Three sessions share a
system prompt and nothing else. The model's own replies go into the history, thinking included, and its tool calls are answered from a snapshot of
this repository, 130 to 1,500 tokens at a time as often as two captured sessions had them (median 560), so the turns stay short and the replies differ.
Sets made before 2026-12-23 answered with about 190 every time. Temperature 0.6, top_p 0.95, thinking at `high`.

Read the lines in this order:

0. **turns an hour at equal work** (`agent_arms.py plain=RUN,RUN profile=RUN`): this decides between two profiles. Tokens a second do not, because a profile can write faster and still make
   every turn longer: with the switches that let streams go on beside a read, two agents on six cards made 52 tokens a second against 46, and 13% fewer turns (3 to 22). Nor do turns
   counted by the clock, which mostly say how long the replies happened to be: three loads of one engine, equally fast alone, made 1,207, 1,192 and 2,028 an hour. At equal reply length,
   equal tool answers and equal luck with the drafts they made 2,111, 2,310 and 1,900.
1. **turn of 100 tokens**: the first word and the speed at their medians. It does not hang on how much a run happened to write.
2. **work**: two or three agents together against each alone. 1.0 means that they get no more done than one after the other would.
3. **longest pause** and **9 in 10 within**: what a user notices.
4. **mean: waits+reads+writes**, and what of a turn lay beside another's read. Totals mislead: a run in which the model happens to write little spends more of
   its time reading, and makes fewer tokens a second with nothing slower. The seconds of a whole turn say where they went.

The first and the last stretch, in which not all of them write, are left out of what is said about several together.

What a run plays is a list of phases (`PHASES="open-a one-a two"`, `ARGS="--turns 10"`):

| Phase | What happens |
|---|---|
| `open-a` to `open-f` | a session's 133,000 tokens are read; d, e and f are a, b and c with a file moved, so they share no more than the system prompt |
| `one-a` ... `one-c`, `two`, `three` | that many agents, each as fast as it can |
| `beside` | two agents while a third session's long prompt is read |
| `fan3`, `fan5` | an agent starts three or five others, and goes on |
| `four`, `six` | on request only: needs `POOL=983040`, room for six times 163,840 tokens |
| `returns1`, `returns2` | on request only: one session gets a tool's answer of about 190 tokens every four seconds (`--every`), come what may, while one or two others write at length: first word and turn of the one, speed and longest gap of the others |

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
- **A third and fourth try** of what a run got wrong, reported beside the score and never in it: `polyglot_replies.py` collects the recorded replies, `POLY_RUNS="ds41-more:high::ds41"` lets aider play
  its first two tries again with them and asks the server from the third on, and `polyglot_four.py` says what came of it. `ds41-kept:high::ds41+thoughts`: the same with the thinking of the earlier
  replies sent along, which aider never does; that needs a front end that lets `drop_thinking` through (#52). Tried against a stand-in: every conversation goes on word for word where it stood.
- **Several runs on one load:** `POLY_RUNS="qwen-high:high: qwen-medium:medium:80"`, each a name, an effort and, if not all, how many of the order. Qwen: `polyglot_qwen.sh`.
- `polyglot_read.py RUN NAME=DIR` compares the exercises done so far with other runs of the same ones; `--table NAME=DIR ...` sets any number beside each other.
- **More streams do not make it faster on six cards:** two exercises at a time write about 60 tokens a second together, four and six no more.

The tests of two exercises (`javascript/affine-cipher` and `resistor-color-trio`) call `toThrowError`, which this image's Jest no longer has. Only a solution that supplies that function itself passes them: Qwen did so once for
each, at the second try. (Corrected 2026-12-23: this said that nobody could pass them.)

## Running

```sh
export BASE=~/sfnx-test/ds41-bench LOCK=~/sfnx-test/gpu-test.lock      # BASE/bench: the clients, agent/, long/, site/, replay/ (private), rehearsed/
flock -w 7200 $LOCK serve/ds41/hold.sh std BUILD 2400 serve/ds41/std_agents.sh LABEL=std PIPE=1
serve/ds41/background.sh $BASE/queue.txt                               # or a list of runs, each only when nobody else wants the cards
```

- `SET="NAME=VALUE ..."`: settings of a run in place of those `fast_serve` makes; other variables on the command line only add to them.
- `CFG="KEY=JSON ..."`: single keys of the server's config for this run, as `CFG="giveway_new_tokens=false"`.
- `FNX_DS41_ROUTE_LOG=/out/routes.txt`: which experts every window picked, numbers only, about 12 MB a minute. Not in a run whose speed is quoted.
- `FNX_BATCH_TRACE=1`: a line a window with the drafts offered, their chances and what was kept. `draft_windows.sh RUN...` sorts them into thinking and answers (`LABEL.windows.md`, all of them in
  `LABEL.windows.jsonl.gz`); for a Polyglot run `draft_windows.py ENGINE_LOG TABLES/RUN.requests.jsonl OUT`. On in every step of `first_hour8.sh`.
- **Look at the box's memory before a run whose speed counts.** File cache left by other jobs can fill it so that a freshly loaded engine finds no room: the kernel then keeps moving pages around the
  pinned ones, the cards stand idle, and 400 tokens a second became 20 (2026-12-23, for 13 minutes, until 86 GB of cache were given back). `uncache.py PATH...` says what of a model's files lies in the
  cache, `--drop` gives it back, without root. `memwatch.py OUT.jsonl` writes down every ten seconds how hard the kernel works at it: `tlb` (shootdowns a second) is a few hundred on a quiet box. `phasemem.py RUN` says it phase by phase: every load is noisy, so what counts is whether the phases are.
- `agent_bench.py --even`: what a turn adds to read is as long in every run, whatever the model asked for. Without it one arm's agents read 91 tokens a second and another's 129, and a read holds up everybody. For every
  comparison of settings from now on; the arms of 2026-12-23 ran without it (`window_rate.py --arms` puts them at the same amount of reading afterwards).
- `window_rate.py RUN...`: windows a second in each phase, how many streams share a pass and how many rows a window carries, from the engine's trace. The replies' lengths and how well a text can be guessed don't move it.
- `serve_report.py RUN [FROM TO]`: a server somebody else used (`first_hour8.sh serve`): how many requests ran at once, how long they waited for a first word, what was read and written, and what the stages did meanwhile.
  It needs `poly_record.py host OUT CONTAINER` beside the server, with `NO_TEXT=1`: then no prompt and no answer is written down.
- `run_facts.py RUN...`: what else a setting changes, a row a run: a long read alone and beside two agents, the turns those two finish meanwhile, the experts on the cards, the least free card memory. `gpu_use.py RUN...`:
  each card's use and power by phase, as nvidia-smi sees them.
- `more_agents.py`, `profile_more.sh`: six, eight and ten agents at once on a service's own config (19 minutes); the engine has to serve as many streams. The client takes `agent_bench.py`'s text and adds four conversations and two phases to it, so that one stays as the sealed runs have it. `best_table.py` and `turns_equal.py` read the new phases.
- `qwen_agents.sh`, `qwen_hour.sh`: the standard benchmark and `hour.sh`'s hour on Qwen Flash-Next's own tree and config, asked the same way.
- `two_models.py LABEL=RUN LABEL=RUN [PHASE...]`: two models in the same agent benchmark as the clients saw them, a row a phase and model: a turn's time, first token and first shown word, tokens read and written, characters a token, the
  share of thinking, cut replies. Turns an hour at equal work are `window_rate.py --arms --tokens`'s.
- `short_reads.sh` (a lab, 9 minutes): an agent's short reads, 48 to 1,100 tokens behind 118,000, under several settings of the bulk read on one load, each from the same state with the same experts (`ARMS=`, the engine's `turns=` harness), and
  every layer's times of the first arm behind them. Nobody writes beside them: what sharing does is `std_agents.sh`'s to say.
- `read_lines.py LABEL=RUN[,RUN] LABEL=RUN[,RUN] [LO-HI ...]`: what a read takes in each arm of a served run, beside whoever writes, from the engine's own line for every bulk read, at the same number of tokens. For changes of the reads that a load's
- `talk_judge.py RUN META.json [API_FOLDER]`: are words that were written elsewhere (by the service under load, or by another engine) likely for this engine alone? It takes the .lgr files of the lab's `logits=TEXT.bin,last:N,16,OUT.lgr` runs. A word drawn at temperature 1 costs its own distribution's entropy on average, so what is over that is the distance between who wrote and who scores: no load has to be made again. `--prove BANK.lgr...` holds the rule against drawn words first: clean ones pass, one wrong word in 3,000 fails. The limits stand in the file and are fixed before a run. Texts are built from saved transcripts, each checked against the lengths that the engine recorded.
  turns can't show: forty freely written turns put a load's mean turn 9 to 17% off, its sixty short reads say the difference within some 40 ms, with one load an arm. Lengths that the change shouldn't touch are the control.
- `idle_states.py [SECONDS [TIMES]]`: how deep the box's cores sleep while a server works, from Linux's own counters, without rights: the share of the time awake and in each idle state, for the CPU pool's cores and the others.
- `stage_share.py RUN`: how much of the time each stage of cards computes, waits for the CPU or for the other stage, a row a phase; `agent_arms.py` prints it for every arm.
- `stream_bill.py SOLO_RUN RUN [PHASE...]`: where a stream's time goes when several agents share the engine, against one that has it alone: waits before its own read, the read, standing still while others are read, longer windows, the client's pause; and what its rate would be without each. SOLO_RUN has `one-a` and
  `one-b` in it, with the same settings. `window_bill.py RUN...`: what a window's time is made of with one, two, four and six agents, from the engine's own accounts every five seconds.
- `long_reads.py RUN/rec/log.jsonl RUN/LABEL.turns.jsonl [LEAST]`: where the seconds until the first word of a whole conversation go that is read beside others: its own pieces, another whole conversation's, the others' short reads, the rest. Needs the engine's log with times (`poly_record.py`), as `hour.sh` has it.
- `best_table.py LABEL=RUN LABEL=RUN`: two models or settings with one, two, four and six agents: tokens a second a stream with its waits in it, turns an hour with equal turns, first words, how fast is read. `phase_card.py PHASE LABEL=RUN...`: one phase in more detail.
- `decode_arms.sh` (a lab): several arms of writing on one load, forwards and backwards, held against the first window by window. `equal_rows.py`: the same for two arms whose rounding differs, at equal rows a window.
- **Fixed replies: the same work in every run** (a lab build whose engine takes a reply's words from a file: `FNX_REPLIES_IN`). Every other count here has to correct for the replies being different in every load. Here the parent writes them down once, and each load plays the same conversations again, prompt for prompt and token for token,
  so a plain clock says who is faster: it drafts, checks, moves experts and shares windows as always. An agent's time runs from a barrier to the end of its last counted request; a phase is worth all counted turns over the mean of the agents' times. No turn is counted in two phases, and until the slowest is through the others go on with turns that do
  not count, the recorded ones behind their piece, over and over (`lap`). What it can't judge: settings that change what is written, and drafts drawn at random.
  - `fixed_run.sh record SET AGENTS LENGTHS` records; `fixed_plan.sh SET N` puts the script and the replies apart and seals the manifest for N equal loads; `fixed_run.sh play MANIFEST SET WHO N` plays one planned load, with its number, build, settings and replies from the manifest, and says at once whether it counts. `--lengths real` with
    a set that has a `lengths.json`: as much to read and to write a turn as real sessions had; `check` with a set of short conversations: a first try of a build.
  - The engine runs in one container (`fixed_serve.sh`: build, model, a bench folder without scripts, one set's replies), the client in another that shares only its network (`fixed_side.sh`). So a build can't see the script, which turns count, or the other set.
  - `script_score.py` holds every load against the manifest before it calculates: the running engine's program, environment and arguments, the front end's config, the model's files, the mounts, the client and how it asks, one hit for each request with that prompt's key, no two loads at the same time. Two attempts with one number are both void unless
    `replace` wrote down before the later one which it replaces. Then nine rules, each against the parent; it prints no order while a load or a rule is missing. `calibrate` says how far equal loads lie apart, and what the rules would see between them.
  - `fixed_final.sh`, `fixed_final.py` run a final with several contestants on one build, each a line of settings, on two sets that nobody has seen. `freeze` checks and seals what every load has to be: build, texts, task sets, whole configs, model files, all by checksum; it refuses a set with a setting the build doesn't know, with the parent's own value, like another's, or that touches one a check sets itself. `lines`
    writes the queue. Every attempt goes into a journal before anything can end it; `again WHAT WHY` gives one up. `plan` queues the scored loads (12 with two contestants, 16 with three) in an order drawn from the manifest's seal, each contestant's two loads on a set as far before the middle as behind it, and `score` prints nothing while an attempt is unaccounted for, or while the turns that agents repeat behind their piece have cost one build more or less reading than another. `test_fixed_final.py` has 107 cases.
  - `first_words.sh WHO N MOMENTS`, `first_words.py`, `first_judge.py`: **does one side make agents wait longer for a first word?** A phase of the final has too few turns to say, and equal loads meet at the same moments. Here four agents play the phase's ten turns round and round, in two halves of five (as far as the engine can go back for free), and every round of 140 s begins with another
    draw of delays, the same for both sides: 16 starting moments and some 670 counted turns a side in four loads of 35 minutes. Judged are the mean and 19 in 20, with the scatter from the pairs of rounds; the rule stands at the judge's head. Beside them short turns, lone long reads and long reads that meet, and turns an hour.
  - **A final played this way,** with all its tables, the rule that both sides broke, and what the referee got wrong: [ds41-round2-final.md](ds41-round2-final.md).
- **Are a contestant's answers as good as the parent's?** Fixed replies can't say, for the words are given. Two checks before the first scored load, each `passed`, `failed` or `not measured`; the last one, for whatever is missing, crashed, outdated or made with other settings, stops the planning and neither passes nor throws out anybody:
  - `answers.sh`, `answers_judge.py` (the rule stands at its head): 11,207 words that the model itself wrote in two agents' conversations, read from the first token on to 180,000, in bulk reads and windows, on one load: with the parent's settings at the beginning and the end, with each contestant's, with the parent once some 1,200 experts have moved (what the contestants are measured by), and in chunks of 2,048 rows
    (how much a harmless change scatters). The engine's own counts prove at each stage where the experts were (`FNX_DS41_CPU_TRACE_CALLS`, in this check only). 4 minutes to load, 32 for the parent's ways, 7 a contestant; one with a setting that only the load of the model reads has a load of its own. `test_answers_judge.py` has 46 cases.
    **Before a freeze it has to run once on the cards with the parent only and shortened cuts, and the judge has to have a verdict on it** (15 minutes): on 25 December the first one stood still on two things that the stand-in engine had let pass, settings that the engine refuses together and a count that it only writes when asked.
  - `answers_mixed.sh`: the engine agent's `mixed.py` (nine kinds of requests at once, each with a code word of its own) with a contestant's settings, 12 minutes. What the engine really was is written down and compared as for a scored load.
- **Rounding over a whole context** (`whole_context.sh`): `read_gate.sh` repeats a turn's last read in every arm, behind a context they all share. This one reads two agent conversations from the first token on, as they are served, with the sums between the cards as fp32, and in chunks of 2,048 rows for comparison. `whole_judge.py` has the rule and says
  what fp32 costs in time; `test_whole_judge.py` tests both.
- **An hour of four agents before anybody relies on a service** (`hour.sh`, `SIDE=hour_side.sh`, `MEM=250g DATA_GIB=176`): the tree's own config, new conversations every quarter. The Engram files are mapped (161 GB), so their pages fill whatever memory there is: a container limit of 228 GB was reached after half an hour of serving, and from then on the kernel
  freed memory inside the engine's page faults, once for 3 seconds. `mem_side.py` writes the memory down every second, `hour_report.py RUN` judges by the rule at its head (its fourth point with equal turns since 25 December 2026, `turns_equal.py`) and gives each pause of over 1.0 s its cause. `DATA_GIB` is the guard on what a process may have of its own; file pages are not limited by it.
- `hold.sh` says at a run's end how often its container came to the memory limit (`limit.txt`).
- `mem_by_process.py OUT CONTAINER` beside a run: who in the container holds which kind of memory every ten seconds (own, shared, file pages, locked), process by process; `mem_by_process.py show RUN` puts the conversations' number and tokens beside it, so that growth with time and growth with the conversations can be told apart. File pages that an earlier run left in the machine's cache aren't charged to the container, even when a process locks them: a limit that held today can be too small after the cache has been cleared (26 December 2026, 28 GB of an n-gram table).
- Several sides against one parent, by what each load happened to write: `one_block.sh` (turns by both counts, first words, answers, the stages; `no_loss.py` has the limits), `round_score.py` (a score over several phases and sets of tasks, with the chance between loads), `load_noise.py` (how many loads it takes to see 3%).
- `line_check.py RUN PHASE`: a setting that goes on and off by itself within one run (`FNX_DS41_READ_LINE_IN_TURN=40`): first words, pauses, waits and tokens a second a stream, on against off.
- `YIELD=1`: the run stops between two cases when somebody waits for the lock. `background.sh` sets it, and never waits for the lock itself.
- `SIDE=script`: something beside the run on the box itself; `polyglot_side.sh` is one. With `GO=1` it starts once the run writes `/out/go`.
- `relay.py` as `SIDE`: the served engine on the box's own `127.0.0.1:8097`, for clients that cannot run in its container (`first_hour8.sh serve BUILD CUT`). A `docker exec` a connection, about 0.1 s. `serve_side.sh` starts it with the recorder beside it (figures only).
- A lab that ends early fails: `lib.sh` counts the runs it was given against those that finished. Before, a program that died after half its list and still returned 0 passed for a whole result.
- A script needs a rehearsal against the stand-in engine first: `rehearse_ci.sh TREE BENCH WORK.sh...`. Its stamp covers the script and the clients it
  uses, and nothing else in `BASE/bench`.
- Captured sessions stay on the box. `replay_agents.py` writes figures and never text.
- `read_sense.py` rebuilds a finished run's conversations and looks whether every reply fits what had just been read: valid calls, files that exist, the
  line number at which a read goes on. It finds text that a read lost or garbled, not one that is slightly off.
- `cut_replies.py` asks a running server what it reads again after a reply that was cut short, by where the reply ended and how it was sent back.
