# DeepSeek on the cards: test plan

Plain scripts in `serve/ds41/`, one lock, no other machinery. Each run fits one hold of the lock and either confirms a setting or kills it.
The settings and what they measured: [ds41-speed.md](ds41-speed.md).

## Setting up

```sh
# on a CI VM or another box, never on the GPU host, at the prefix the runs mount it under (/opt/sfnx-ds41-opus)
make -j18 ARCH=70 FNX_MODEL=ds41 FNX_NCARD=6 bin/fnx_run bin/sfnx bin/ds41_{ring,attn,mxs,dense,kern}_test
# on the GPU host
export BASE=~/sfnx-test/ds41-opus LOCK=~/sfnx-test/gpu-test.lock   # the tree above goes to $BASE/builds/TAG
cd $BASE/builds/TAG && mkdir -p $BASE/bench && cp serve/ds41/serve_ab.py $BASE/bench/
python3 serve/ds41/held_prompts.py $BASE/bench/held      # needs `regex`; prints the manifest's hash, 26c8b20818a2d1dd
python3 serve/ds41/long_prompts.py make $BASE/bench/long 8k 16k 64k 128k; python3 serve/ds41/agent_turns.py $BASE/bench/agent
uv pip install --target $BASE/bench/site --python-version 3.12 --python-platform x86_64-manylinux_2_28 --only-binary :all: regex jinja2 psutil
```

`$BASE/bench/pair-requests.json` holds the 15 graded requests and `$BASE/bench/force/*.lgr` the forced texts of `quality.sh`; both came from
earlier runs and are on the box.

## The runs

```sh
# Export the directory of model files and the GPU UUIDs in stage order.
export MODELS=/path/to/model-files
export CARDS=...   # comma-separated, one stage at a time
run() { flock -w 7200 $LOCK serve/ds41/hold.sh $1 $BASE/builds/TAG $2 serve/ds41/$1.sh "${@:3}"; }
run kernels 300
run switches 1500
run quality 1200
run reads 1800
run streams 1200
run rare 1500
run served 2700
run agents 1500
run served 2700 B=table                                                 # the table at the top of ds41-speed.md again
run served 2700 A=new B=new-more MORE_more="FNX_DS41_FETCH=1"           # one more setting on top
```

`hold.sh` takes no script that was not rehearsed: `serve/ds41/rehearse.sh BUILD BENCH WORK.sh [NAME=VALUE ...]`, on a box with docker and without the cards, runs it
from end to end with a stand-in for every program, and prints a stamp to put into `$BASE/bench/rehearsed/`. A change to the script or to
the client in `bench/` voids the stamp. A missing file or a wrong group shows there in a minute, not after five minutes of loading.

Give it the settings that stand behind the script in the hold's line (and `CARDS=0,1,2,3,4,5,6,7` for eight cards), and with `REAL=` the build's own `bin/fnx_run`: then the real
lab goes over every line that the script makes, up to where it would load the model. It says at once which run asks for settings that do not go together. The lab does the same at the start of
every hold, so such a line ends after a second there, too, and not behind the load.

| Run | Time | Confirms | Kills a setting when |
|---|---|---|---|
| `kernels` | 2 min | every rewritten kernel against the one it replaces, and their speeds | any test fails |
| `switches` | 15 min | each switch alone, then together, on one load, the old stack first, in the middle and last | it is not faster than the old stack's **later** arms, or a same-bits switch changes a token |
| `window` | 25 min, 20 | the eight settings of `FNX_DS41_WINDOW_FAST` ([ds41-window.md](ds41-window.md)): each kernel against what it stands for, then all of them, all but one and each alone on one load, 1 to 16 rows, a long and a short conversation together, temperature 0.6 | a kernel's test fails; a token or a score changes; the window is not shorter in both halves of the lab |
| `quality` | 12 min | old and new attention on the same forced texts, against the CPU reference | the new one is further from the reference than the old |
| `reads` | 25 min | prompts in bulk from 190 to 128,000 tokens; what leaving rows out changes beside what other chunks change anyway; logits against the windows' | a rate falls; the difference is larger than the other chunks' |
| `streams` | 15 min | two, three and six streams: one window or two, a graph a split or one a row count | two groups are slower; the graphs change a token |
| `rare` | 20 min | what a server seldom meets: stopped reads, parked lanes, short last chunks, ring tags that come round, cards without room for graphs, the drafter on another card | a comparison fails (the lab ends with 3), or a token differs |
| `agents` | 15 min | two agents with 133,000 tokens each, alone and together; a client that hangs up; held-out and graded prompts at temperature 0.6 | a turn or the pair is slower |
| `served` | 42 min | the whole stack through the server in both orders: 27 graded, 18 extended and 12 held-out requests | a graded case fails, a request errors, or one client is slower |

Results are in `$BASE/runs/TIME-NAME/`: `summary.txt`, then `python3 serve/ds41/table.py DIR old new` for a lab run,
`python3 serve/ds41/judge.py REF.lgr A.lgr B.lgr` for logits, `*.jsonl` (a line a request, with its text) for the server. `hold.sh` refuses busy
cards, stops at 81 C, under 10 GiB of host memory, under 15 GB of disk or at its limit, waits for 0 MiB on every card, and lets the lock go
if it dies.

What made numbers lie here:

- **The first arm of a process is slow.** New text reads its Engram rows from the disk, 7-9 ms a window without `FNX_DS41_ENGRAM_AHEAD`. Compare
  with an old-stack arm that ran later, or run every prompt once untimed.
- **A load after another job can put CPU experts on the wrong socket.** The log's `CpuPool: part 0 (node 0): N of M ... on its node` should
  say all of them; both served baselines had 11-12% elsewhere. `FNX_DS41_ARENA_BIND=1` makes it so.
- **A placement that has followed a prompt flatters the next run of it**: 79.8, 98.0 and 100.6 tok/s after one adaptive pass over three prompts,
  73.7, 81.6 and 88.9 before. `FNX_DS41_ADAPT_RESET=1` starts an Engine on the placement of the load.
- **A lab run meets a few layouts of lanes and rows, a server hundreds.** Each is a graph in VRAM: what fits in the lab can run out in a server.
- **A profiler makes graph launches ten times slower** (0.8 ms a window for four cards became 9). Never read launch costs from a trace.

## Eight cards

**Where to put the new cards.** The board has eight x16 positions, four on each socket. The six V100s fill the four on node 0 and two on node 1
(84, 85); the other two on node 1 hold the P100 (88) and the P40 (89). So two more V100s mean those two come out, and the new 32 GB ones go
into their places: 2x32 + 2x16 GB on each socket. Do not move cards between sockets to get four 32 GB ones on node 0: the planner finds room for
as many experts either way (table), and a stage's sums stay on one socket in both.

| Layout, split | Experts in VRAM, stage 0 + stage 1 | Cold experts a decode window: code, other text |
|---|---|---|
| six cards, 27 | 3,992 + 1,474 with 640 MiB free (3,873 + 1,431 with 1,024) | 176, 235 (28 and 37 ms of CPU) |
| 2x32 + 2x16 a socket, 21 | about 4,250 + 4,740; 3,671 + 4,172 without the compact plan | 72, 141 (11 and 22 ms) |
| 4x32 on node 0, 4x16 on node 1, 27 | 5,398 + 2,472 without the compact plan | 93, 166 (the row above without it: 102, 171) |

**Where to cut: 22, then 20.** The recorded picks replayed for two streams with a window each, the drafter on the second stage's first card and experts that
move, 8,600 of them in VRAM (derived: on six cards the same model's waits are within a third of what was measured):

| | cut 22: ms between windows; how long each stage waits for the CPU | cut 20 |
|---|---|---|
| two that write code | 20.2; 7% and 2% | 21.4; 4% and 4% |
| code and prose | 20.4; 17% and 9% | 21.5; 12% and 12% |
| two that write prose | 20.8; 31% and 19% | 22.3; 24% and 24% |

The draft's 4.6 ms are the second stage's, so it gets fewer layers. At 20 nothing goes from one socket to the other but a row's streams, for layer 20 makes the last
compressed rows, and a short read is quicker. What counts is a whole turn of an agent; the cards decide.

The first row's experts in the table above are measured; the others are the planner's. Its last column counts the recorded picks of 14 prompts no setting was
chosen on against each placement, at the 0.158 ms a cold expert takes, with experts that stay.

**Peers.** `nvidia-smi topo -p2p w` must say OK between all four cards of a socket. Between sockets it says TNS (not supported) on this board;
nothing needs it: a stage is a socket, and the rows between stages go through host memory once a window (0.2 ms).

**What changes in the commands.**

```sh
make -j18 ARCH=70 FNX_MODEL=ds41 FNX_NCARD=8 bin/fnx_run bin/sfnx card-tests
export CARDS=...        # eight full UUIDs, node 0's four first, a 32 GB card first of all (it holds the draft)
export FNX_STAGES=0-3:0-22,4-7:22-40   # node 1's cards a 32 GB one first too
export FNX_DSPARK_DEVICE=4              # the drafter on the last stage's first card, where no window runs beside it; 0 is the first stage's
```

Then the same runs in the same order. `card_tests.sh` comes first: it runs every test program that needs a card, and sums over four cards on node 1, which nothing has done yet. In the
load's log look for: `peer stores` OK on both stages, both arena parts on their own node, and at least 700 MiB free on every card.

**What to expect.** The first stage waited for the CPU 29 to 43% of its time on six cards. For code that nearly goes away, and the cards decide; for prose a good
part stays. An expert that moves costs the first stage's cards 0.5 ms, ten a window do: for code that is more than the wait they save. Two 250 W cards take the places of two 250 W cards. The P100 runs the voice
containers today; they need another home first.
