# Flash-Next on six V100s, against four

`run.sh` runs one plan of `bench.py` in a container of its own, under the box's GPU lock, and ends it on a time limit, a
card at 81 C, unreadable sensors, under 10 GiB of memory or 16 GB of disk, or its caller gone. It starts and stops
nothing else. A plan (`plans/*.json`) names layouts and tests; each layout in its `order` is a fresh load, so naming one
twice is a repeat and `a b b a` cancels a drift. Every request, answer and log goes to `runs/TIME-NAME/`; the medians are
at the end of its `bench.log`.

## Setup

    <dir>/six/            this folder, with host.env made from host.env.example
    <dir>/trees/NAME/     bin/sfnx (FNX_NCARD=4), bin/sfnx_stage_f2 (FNX_NCARD=2 bin/sfnx_stage), bin/fnx_run, bin/batch_test,
                          bin/sample_test, data/, ref/, front/, serve/
    <dir>/runs/

    ssh gpuhost bash <dir>/six/run.sh NAME MINUTES TREE PLAN[,PLAN...] [--only LAYOUT,...] < <(sleep 9000)

`MEM_GIB` (120) caps the container's memory, `LOCK_WAIT` (7200) the wait for the lock. The held `stdin` is the caller's
sign of life.

## What to run, in this order

| Plan | Minutes | Answers |
|---|---|---|
| `smoke` | 10 | both layouts load, answer, stop a reply and a long read, read six 73k prompts at once without a stall |
| `exact` | 14 | windows ahead give plain windows' logits, byte for byte, with every expert in VRAM and with some in RAM; one let go past the end of a K/V page leaves the lane its own pages, in both processes, and a conversation that is saved and brought back there goes on the same; so does one parked after a reply that ended over a guess; a read stopped after any pass keeps the pages of what it read, one of no tokens takes none; a saved state that cannot be dropped, the other process held still, ends both at once; the first window and draft on pages just lent |
| `right` | 55 | the sums straight to every card on their own (`sum_direct_test`, no model); a second lane on pages the pool has lent, through a reset and a give-back; the logits against llama.cpp's; lanes together against each alone, also while the pools lend; four minutes of mixed traffic; sampled output with windows ahead against plain sampling (`sample_test`); the front end when a client leaves in the middle of a reply or of a long read, when an engine process is killed, on a clean stop; the coding check's answers, thinking off and on, on both layouts |
| `six` | 35 | the recommended six cards against four: one stream, conversations taking turns, short prompts, agent turns, 2 to 6 streams, long conversations, 73k prompts alone, beside a decoding lane and six at once; then six 200k conversations |
| `options` | 50, in two parts | what moves between cards and how long it takes (`xfer`, `xfer-last`, `pipe2`: no model); the sums straight to every card, with their logits and lanes checked; a lone stream 100k tokens deep, three seeds, without windows ahead and on four cards (`six` has it with them); the first stage's other settings, one at a time; `prof`, `prof-depth`: every kernel of every card in a few rounds of each kind of work, for `window.py` (what a window spends on moving rows, waiting and work) |
| `drafts` | 15 | the draft layer's experts made from the BF16 checkpoint against Strata's Q2_0, a dozen seeds of sampled replies among the tests |
| `together` | 14 | `FNX_DRAFT_LANES`: every lane its tokens alone, the same tokens with and without, the speed on six cards and four |
| `sums` | 7 | what the rounding of the sums between cards does to the logits, against fp32 sums, over nine texts |
| `eight`, `two-four` | 75, 4 | below |
| `eighttwo` | 16 | eight cards as two engines of four, a socket each, both loaded and at work at the same time, against one of 4 + 4: 1 to 8 streams, the same after 50k tokens each, an agent's turn and a 73k prompt beside writers, room for long conversations (`MEM_GIB=160`: two engines keep experts in RAM) |
| `eightmore` | 18 | this branch's switches on eight cards, those with six-card numbers together, then one at a time |

`exact` and `right` pass or fail (the run's exit code; the coding answers are for reading). A run holds the cards from its
first load to its last: where they are shared, one run in the queue at a time, and short plans together in it, whole or in
part (45 minutes at most):

    run.sh NAME 45 TREE right,six --only front-six,front-four,panel-six,panel-four,churn,six,four,six-full

The six- and eight-card services take the draft layer's experts from `experts-q4_0.bin` in its folder (`draft` in
`host.env`), made once from the checkpoint's tensors: `tools/mtp_experts.py q4_0 TENSORS OUT`, 1.4 GB. Without it, set
`FNX_MTP_EXPERTS=q2_0` for both processes.

`right` wants llama.cpp's references in the tree, `ref/lgr/llama_cuda_code1.lgr` and `_edit1.lgr` (made with
`ref/fnx_logref`, docs/verification.md).

Decode speeds count from the first token on. With two stages the first window also waits for the last one's pass of the
prompt (0.6 s after 100k tokens), which is part of the first token's time.

Greedy answers (`edit1`, `code1`) should be the same between layouts for most of their length: the sums between cards are
rounded to 16 bits in another order, so two near-equal tokens can swap. Sampled answers part early, also between the same
layout with windows ahead on and off: a guess's drafts take random draws of their own, so the same seed then gives
another sample of the same distribution. `right` runs both sides of that: with `FNX_AHEAD_MIN=2` no guess is made and the
tokens are plain windows' own.

## The six-card settings

`serve/sfnx-6card.json`, which the plans load as it is (`"serve"` in a layout). Beside the four-card service's:

    first (0-3):  FNX_LAYERS=0,36   FNX_ARENA=1  FNX_PAR_CAPTURE=1  FNX_RING_DIRECT=1
                  FNX_READ_TAIL=15  FNX_READ_DECODE_SHARE=0.2  FNX_AHEAD=1
    last (4-5):   FNX_LAYERS=36,48  FNX_ARENA=1  FNX_PAR_CAPTURE=1  FNX_RING_DIRECT=1

Nothing else on the cards when it loads: each process sizes its K/V pool from the VRAM that is free then, and holds back
512 MiB a card for what it allocates in use (768 on the first with `FNX_AHEAD=1`; `FNX_ARENA_RESERVE_MIB`). An engine
that was killed keeps its memory until it is a zombie, a second or more after its files in `/proc` are gone.

## Switches

| Switch | Process | Off | What it is |
|---|---|---|---|
| `split` (`FNX_LAYERS`) | both | 34 | the first layer of the last stage; 36 is the smallest that keeps every expert in VRAM |
| `FNX_ARENA` | both | 0 | K/V pages lent from the coldest experts' slots as conversations grow; 0: a fixed pool |
| `FNX_AHEAD` | first | 0 | one stream: the first stage starts the next window on a guess while the last works |
| `FNX_READ_TAIL` | first | 0 | a prompt's last few tokens ride in its first window in place of a pass of their own |
| `FNX_READ_DECODE_SHARE` | first | 0 | the share of the time decoding lanes get while a long prompt is read. A 73k prompt beside one lane: 16.7 s and 3 tok/s at 0, 18.4 and 16 at 0.1, 20.5 and 34 at 0.2, 23.2 and 51 at 0.3 |
| `FNX_PAR_CAPTURE` | both | 0 | a window's graph captured on every card at once |
| `FNX_RING_DIRECT` | both | 0 | a window's sums straight to every card, not around the ring |
| `FNX_DRAFT_LANES` | first | 0 | several streams: their draft calls in one, a position of the chains at a time. Six streams of new code: 345 to 404 tok/s on four cards, nothing on six, whose last stage waits anyway; on in the eight-card service |
| `FNX_MTP_EXPERTS` | both | q2_0 | (default q4_0) the draft layer's experts: from the BF16 checkpoint, or Strata's Q2_0, unpacked to as many bytes of VRAM. Q4_0 is 4% faster on new code and 2% on prose, on six cards and on four |
| `FNX_PIPE_TELL` | first | 0 | (default 1) a prompt pass goes to the last stage after the windows beside it |

## Eight cards

Two equal stages of four, each on a socket of its own: 2 x 32 GB and 2 x 16 GB behind two PCIe switches, all four CUDA
peers of each other (no card is one across the sockets, and an engine refuses a pair that are not as it starts).
`serve/sfnx-8card.json` is the six-card service with layers 26 to 47 on cards 4 to 7, by the last stage's program built
for four cards like the first's, on all of the second socket's cores:

    make FNX_NCARD=4 bin/sfnx bin/sfnx_stage && cp bin/sfnx_stage bin/sfnx_stage_f4

`cards` in `host.env` then lists all eight in PCI order. The plan `eight`, in three holds:

    run.sh links8 30 TREE eight --only links,links-last,second-alone,exact8,code8,edit8,picture8,batch8,together8,churn8
    run.sh speed8 45 TREE eight --only eight,cut27,cut25,cut28,eight-plain,eight-apart,four8
    run.sh long8  45 TREE eight --only eight-deep,eight-soak,eight-front

`links`, `links-last`: every pair in a stage about 1 us a hop, as on six cards (0.9 behind one switch, 1.1 across the
two); a pair without peer access fails at once. `second-alone` is the four-card engine on the second socket by itself:
new cards that are well give the four-card figures of the first (`four8`). Before that, new cards want their whole VRAM
behind BAR1 (`nvidia-smi -q -d MEMORY`) and `OK` between all four in `nvidia-smi topo -p2p w`.

**The cut.** 26, by `bin/split_plan`: up to 27 layers the first stage's cards hold even shares of its experts (5,5,5,5
of 20 blocks); from 28 its 16 GB cards are short, the shares are 6,6,4,4, and the 32 GB cards do a fifth more of every
layer's expert work than an even share. The last stage's are even at any cut from 22. Every expert fits in VRAM. The
first stage has 4,155 K/V pages of its own at 26 (2,860 at 27, 5,450 at 25), the last 7,384; six conversations of 200k
tokens take 6,765, and what is missing the coldest experts lend. By the six cards' timings the stages would be even near
30 for decoding, as the last one also runs the head and every lane's draft calls (3 to 5 ms a window), and near 25 for
long prompts; `cut27`, `cut25` and `cut28` measure it. `FNX_DRAFT_LANES=1`, on in that service file, takes most of the
lanes' draft calls off the last stage (`eight-apart`: without).

`two-four` tries that last stage's program on six cards, two first (`bin/sfnx` and `bin/fnx_run` built with
`FNX_NCARD=2`, as `bin/sfnx_f2`, `bin/fnx_run_f2`) and four last, the 16 GB pair before the 32 GB one as on the second
socket.

**Two engines instead.** Each socket could also run a four-card engine of its own (`serve/sfnx-4card.json`), a router
before them: every stream at `four8`'s speeds, twice the lanes, and a failure takes half of them. Two stages are better
for a lone stream and for long prompts. For many streams at once they need not be: six streams on four cards make 404
tok/s with `FNX_DRAFT_LANES=1`, so two such engines could make about 800 between twelve; compare `eight`'s six lanes
with that.
