# DeepSeek V4.1 Flash: speed settings

Everything here is off by default but the batch planner's row prices and the one graph a row count (`FNX_DS41_GRAPH_BY_ROWS`). Measured on the box's six V100s (stage 0: 2x32 GB + 2x16 GB on NUMA
node 0, layers 0-26; stage 1: 2x16 GB on node 1, layers 27-39), UD-Q4_K_XL, 34 CPU threads, DSpark drafts of five. In
`serve/ds41/lib.sh`, `fast_serve` is the whole set for a server and `table_serve` the smaller one this table was measured with
(`serve/ds41/served.sh`, `A=old B=table`).

| Through the server, two loads each, in the order old, new, new, old | Old stack | New settings | Maya v1.2.35 |
|---|---|---|---|
| **12 held-out prompts, one client**, tok/s | 26.4 (16-38) | 49.2 and 49.1 (27-79) |  |
| **15 graded coding cases, one client**, tok/s | 49.2 and 49.6 (44-54) | 100.9 and 100.6 (94-107) | 71.2 |
| first reply, median | 1.45 s and 1.41 s | 0.92 s and 0.93 s | 1.45 s |
| 6 long answers, one client, tok/s | 38.9 | 80.6 |  |
| 6 long answers, three clients at a time, all together | 44.0 / 44.3 | 85.1 / 82.8 |  |
| 6 long answers, six clients | 51.1 | 91.0 |  |
| 6 graded cases at once, all together, four bursts | 44.5 / 47.6 / 44.8 / 48.6 | 75.2 / 80.2 / 76.0 / 81.2 | 39.5 / 47.0 |

That was at 4,096 tokens of context for six lanes, greedy, with experts that stay where they are and prompts read in windows. With `fast_serve`,
262,144 tokens of context and temperature 0.6 for all but the graded cases, one load (`serve/ds41/agents.sh`): held-out 65.1 tok/s (43-98), first
reply 0.47 s; graded 113.5 (91-123), 0.63 s.

One stream's rate is from its first token to its last; "all together" counts every token from the first request to the last token, prompts
included. The expert placement is the shipped one in every arm of the table. The graded cases are five tasks three times over; the new
settings give 102, 98 and 103 tok/s by pass, so the repeats do not carry them. Maya's figures are the archived run of the same 27 requests on
the same six cards. The older record of the old stack is 52.98 tok/s. Both its loads here had 11 to 12% of one socket's experts on the other, and
each read the first pass's Engram rows from the disk: 46 tok/s, then 50 and 51.

All 27 graded answers of either stack pass their checks. Of the 18 extended ones 15 pass on either: ttl-cache reaches its 1,024-token limit
before its code is complete, in every arm.

## Agents with long conversations

Two coding agents through the server (`serve/ds41/agents.sh`): conversations of 133,000 tokens that share an 18,600-token system prompt, then
short turns, a tool's answer in, a sentence and a tool call out. Temperature 0.6, one load.

| | One agent | Both at once |
|---|---|---|
| the conversation's first read | 133,240 tokens in 73.9 s | 78.2 s the second one's |
| a turn's new tokens, first reply | 193, 0.80 s (0.65 reading) | 189, 0.84 s |
| written | 90 tokens at 101 tok/s | 54 to 90 at 56 |
| a turn | 1.6 s | 2.3 s |
| **tokens a second over whole turns, reads included** | 53.2 | 47.5 the two together |

Two agents get no more done than one: a turn's read takes 0.65 s, both agents' reads are half of the time, and each stops the other's stream.
A client that hangs up in the middle of a 64,000-token read leaves what was read (31,911 tokens after four seconds), and a short request behind
it is answered in 0.7 s.

## Where a decode window goes

A round is a draft and a window that checks one token and up to five drafted ones. Through the server a round of the graded cases took 105.6 ms
on the old stack and takes 51.1 with the new settings, for the same 5.13 tokens: the drafts are as good as before, the whole gain is time. In
the lab a window was about 90 ms and the draft 9.5. The rows below are what each setting took away there, on the same load, three prompts,
against arms of the old stack run **after** the setting's own.

| Setting | ms off a window | Tokens |
|---|---|---|
| `FNX_DS41_ATTN_FAST=1` | 17 to 21 | rounding differs |
| `FNX_DS41_COMPACT=1` with `FNX_DS41_MX_SPLIT=1` | 11 to 13 | other experts on the CPU, so rounding differs |
| `FNX_DS41_RING=1` | 5.0 to 5.7 | the same |
| `FNX_DS41_DRAFT_FAST=1` | 3.8 to 5.5 | the same |
| `FNX_DS41_WARM=3` | 1.6 to 3.3 | the same |
| `FNX_DS41_HINT=1` on top of it | 0.6 | the same |
| `FNX_DS41_SUM_FIRST=1` | 0.5 to 1.0 | rounding differs |
| `FNX_DS41_DENSE_FAST=1` | not measured alone; 47 us a layer less on stage 0 and 75 on stage 1 at six rows | the same |

Ten held-out prompts, 160 tokens each, every arm from the placement of the load:

| Setting | ms a window | tok/s |
|---|---|---|
| all of the above | 53.5 | 49.6 |
| and `FNX_DS41_ATTN_MMA=1` | 52.0 | 50.4 |
| and `FNX_DS41_ADAPT=1` | 45.1 | 57.7 |
| the same, what moves copied at once and not in an idle half (`FNX_DS41_ADAPT_IDLE=0`) | 46.9 | 55.5 |

As a lane fills, the picks of compressed rows look at more of them:

| Tokens in the lane | without `FNX_DS41_TOP_FAST` | with it |
|---|---|---|
| 64,000 | 72.2 ms a window, 47.2 tok/s | 61.6, 55.2 |
| 128,000 | 83.4, 40.0 | 63.5, 52.5 |

What is left is the CPU. An expert is 18.8 MB and the pool reads 133 GB/s, near what eight channels give, so a cold expert costs its read,
0.14 ms, with up to three or four rows; from there its rows count, 0.18 to 0.19 ms with six. Only fewer cold experts, or reading them while
the cards work, make a window shorter.

## Reading prompts

| Tokens | Rows a second | Prompt windows, new settings | Old stack | Maya v1.2.35 |
|---|---|---|---|---|
| 190, on the placement of the load | 204 | 154 | 94-99 |  |
| 2,047 | 853 to 910 |  |  | 106 |
| 2,915 | 1,058 |  |  |  |
| 13,583 | 1,705 and 1,739; 1,904 and 1,916 two chunks at once |  |  | 240 |
| 63,833 | 2,087; 2,342 |  |  |  |
| 128,833 | 2,404 two at once |  |  |  |
| 133,240, through the server, before the pool's loops were rewritten | 1,803 |  |  |  |
| 190 behind 134,000, the same | 300 |  |  |  |

**`FNX_DS41_BULK_ROWS=4096`** (512 to 8,192; needs `FNX_DS41_COMPACT=1`, `FNX_DS41_PROMPT_ROWS=32` and `FNX_DS41_PROMPT_PIPELINE=1`) takes a prompt
through the model that many rows at a time, a layer at a time, one chunk on each stage. It needs two stages: with one, the load ends with an error.

- A layer's cold experts are wanted once for the whole chunk, not once for every 32 rows of it. Either the CPU computes one (a read from RAM and
  a little for every row) or the stage's cards get a copy (0.8 ms of the links two cards share, whatever its rows). `FNX_DS41_BULK_COPY=1` deals
  them out so that both sides end together; 0 copies none, 2 all.
- The copies go through buffers of four experts, up to six a card: as many as fit into room that the attention half of the same layer takes there anyway, and three at
  least. With three the fourth copy waited for all the layer's experts in VRAM. Six buffers read the first 132,000 tokens of a conversation in 50.9 s, not 54.6, and 114,000
  behind a shared beginning in 40.6 s, not 44.8 (eight cards). No expert less in VRAM, and the same bits with the experts at the same places. (Beside a stream that writes, an
  expert may change its place a layer sooner or later when a read's speed changes, whatever changed it.) Reads under about 2,000 tokens gain nothing.
- **Rows nobody will read again are left out** (`FNX_DS41_BULK_SKIP=1`). Above layer 20 a row is seen only by the 127 behind it, so a layer needs a
  prompt's last 128 rows and 127 more for every layer above it: all of them up to layer 20, 2,414 at layer 21, 128 at layer 39. What is
  kept does not change by a bit; the contract test walks what reads what and holds the rule to it. The draft begins from the last 128 rows,
  whichever chunks have them. 2,047 rows go 1.26 times as fast for it, 2,915 1.37
  times. A read stopped on the way is good for one thing, reading on, until it has reached the end it was planned for.
- `FNX_DS41_BULK_AT_ONCE=2`: two chunks go through the first stage at once, one computing while the other waits for its experts. 10 to 12% faster
  from two chunks on, for a second set of buffers on the first stage's cards. The same tokens.
- `FNX_DS41_BULK_LEAST` (64) is the shortest read that goes this way; 32 is better with experts that move, which learn from it.
- `FNX_DS41_BULK_SHARED=1024`: the server reads this way beside streams that decode too, in chunks of so many rows, each followed by as much
  time for the streams.
- `FNX_DS41_BULK_BESIDE=8`: the streams' windows run between the read's layers instead, and the CPU takes the read's experts in pieces, so that a window
  waits for one of them and not for the layer's. Eight experts each in a read of some hundred rows. A long one has room for fewer pieces, `_BULK_ROWS` over
  the chunk's rows of them: two a layer with 4,096 and chunks of 2,048, one with chunks as long as the room. The same bits whether anybody is there or not,
  other ones than without: a row's experts are added up in other pieces.

  | a prompt of 191 tokens read beside streams that write, six cards, experts stay | one, code | one, prose | two, code |
  |---|---|---|---|
  | each alone | 0.92 s, 78 tok/s | 59 tok/s | 105 tok/s |
  | the streams stand still | 0.92 s, 0 | 0.92 s, 0 | |
  | `_BULK_BESIDE=8` | 1.96 s, 55 | 1.71 s, 38 | 2.07 s, 65 |

  Together they get 18 to 23% more done than one after the other, with two streams 4 to 7%, and with a prompt of 13,600 tokens nothing: both want the CPU and
  its RAM.
- `FNX_DS41_BULK_BESIDE_FROM=N`: only beside a read with N rows to go or more; a shorter one has the cards to itself. In the table's last column the read takes 1.15 s
  longer, and the two streams get 0.13 s of writing more than if they had waited for it. So sharing is for long reads, beside which they would stand still for a minute.
  The same bits as without. Not measured with agents yet.
- **`FNX_DS41_READ_LINE=2`** (off by default; needs `_BULK_BESIDE` and `_BULK_SHARED`): short reads one behind the other. A read has one stage at a time, and the other
  four cards stand still; with six agents some read or other is waiting most of the time. So a request is answered as soon as its read has begun, the front end sends
  the next one, and that begins on the first stage while the last is on the second. At most two are on their way, with `FNX_DS41_READ_LINE_ROWS` (2,048) tokens together: a window
  that gets in between waits for the CPU's part in a layer of both. A larger second one waits until the first is through.
  - It is for text of one piece, `_BULK_LEAST` to `_BULK_SHARED` tokens, with no stop to keep a state at on the way. A shorter one is read in windows, between the others' layers.
    Everything else is read as before, once those on their way are through.
  - `=1` only has the next request ready, which then begins when the last one is through.
  - Whoever writes stands still for `FNX_DS41_READ_LINE_STAND_MS` (150), and then for the one thing that was begun by then: 189 ms at the longest in 2,488 windows with four and
    six agents. Then everybody has a window between two of the reads' layers, whatever else waits, and the reads hold back until it is through. They do so too while a finished
    read has its first word, or a prompt of under 33 tokens is read: those are windows of their own, for which whoever writes stands still as well. (At first nobody held back,
    and the limit was 250. With six agents the longest pause in a reply went from 0.8 to 1.3 s.)
    `FNX_BATCH_TRACE=1` has a line for each such window: when it began, how long after the last one and why, and how long it took.
    Beside a single read of `_BULK_BESIDE_FROM` rows or more they go on all the time, as without.
  - A request that is let in may have a conversation copied to host memory, for room or for its lane, and its own copied back. Whoever writes has a window right before each time,
    so they stand still for one copy at a time: 0.14 s there for 174,701 tokens and 0.10 s back for 180,603, the longest measured, and so about 0.2 s with 262,144.
    (Without that window the three longest stands of six agents were 209, 286 and 310 ms, 180 to 223 of them such copies.)
  - The same bits as reads one after the other, as long as no expert changes its place: none does while a read is on its way, and the CPU's part of a read does not
    depend on who else reads. `lanes_decode line=A.bin,B.bin` compares them; on eight cards they were the same in every lane, also beside one that writes. Prompts of 2,048,
    1,000, 500 and 200 tokens took 2.9 s there with their first words, the reads alone one after another 3.6 s.
  - `_READ_LINE_BESIDE_TO=1024` (off by default): one read alone in line shares the cards with whoever writes, window by window, from `_BULK_BESIDE_FROM` tokens on, but only below 1,024. A larger one has them
    to itself, as a short one has, and whoever writes gets a window once they have stood still for `_STAND_MS`.
  - `_READ_LINE_IN_TURN=60`, for measuring: on for a minute and off for a minute, over and over, and the log says when (`sfnx: 1234.567 s: prompts go in line from here on`). Two loads of
    one server differ by a few percent, more than some of the limits it is judged by.
  - The answer comes too early for the read's time: `DONE` says 0 ms, and `BDONE` has the milliseconds as one word more.
  - Where the K/V pool has no page left for the only one who writes, they wait until something has moved, a read's end at the latest. A stream that was paused for want of pages
    comes back once no read is on its way, and until then no other request joins those that are. A request is refused for want of pages only where nobody writes or is being read.
  - A request has its lane chosen once, and is read there. How (in line, in windows, or with the stages to itself) is decided when its pages are there, and done at once.
  - Where conversations are copied for a prompt, the lane's own to host memory or another one back from there, whoever writes has a window right before, and then none until both copies are done:
    0.22 s with the longest conversations measured (155,000 tokens out, 181,000 in), 0.32 s at the worst of 205 times, about 0.35 s with two full contexts. With a window between them a prompt held pages
    for a conversation that was not there yet, and a writer who needed one had the prompt's lane emptied for it.
  - A stop that comes before a stage has begun the prompt is heard: nothing is read. The stage asks as it is about to begin it, and the request leaves the line. A stop
    behind that is too late for the read, as nothing stops a chunk: it ends, the request ends with it, cancelled, and its lane keeps the tokens.
- **Tried and dropped: a read with streams of its own on the cards** (#57, closed; the code is on the branch `ds41/read-track-20261223`). With `_BULK_BESIDE` the read's kernels stand in the
  windows' stream, behind each whole pass. On streams of their own they would compute while a window waits for the CPU, was the idea. But on eight cards a stage waits for it only 2 to 9% of the
  time; mostly both want the cards, and there they slow each other down more than taking turns would: a window beside the read takes twice as long as alone.

  | a prompt of 191 tokens read beside streams that write, eight cards (4+4 at layer 20), experts stay | one, code | one, prose | two, code | done together |
  |---|---|---|---|---|
  | each alone | 0.46 s, 113 tok/s | 81 tok/s | 157 tok/s | 1 |
  | `_BULK_BESIDE=8` | 1.24 s, 89 | 1.11 s, 63 | 1.16 s, 109 | 1.15 |
  | `_BULK_BESIDE=4` | 1.32 s, 91 | 1.12 s, 55 | 1.13 s, 100 | 1.09 |
  | 4, the read on streams of its own | 0.68 s, 54 | 0.68 s, 29 | 0.71 s, 92 | 1.14 |
  | 4, and the windows' streams first | 0.75 s, 60 | 0.70 s, 37 | 0.71 s, 103 | 1.18 |

  Done together: how much of both in that time, against one after the other. The read is through 40% sooner and the streams pay for it. A gain of 0.15 had been set as the least that is worth
  the code; two runs of a setting lie up to 0.05 apart. The same tokens and bits everywhere. The likely cause, not traced: a pass is hundreds of small kernels one after the other, and each
  stands behind whatever large one of the read's is running. Not measured: the windows' boundaries cut in two as well, and six cards. A test without a model had promised 1.4 and a replay 1.4
  to 1.5: for two jobs on one card only the engine itself counts (2026-12-23).

  Whoever puts kernels on another stream beside the windows all the same: none of them may wait on the card, not for another card, the CPU or its own other blocks (`HC_APART`); every stream
  should have a hardware queue of its own (the driver gives a program 8, a card has 12 to 14 streams; `CUDA_DEVICE_MAX_CONNECTIONS=32` before its first call); and no expert may change its place in
  the cards' tables while such kernels look at them.
- `FNX_DS41_BULK_QUICK=7`, a sum of bits: what a short read loses between the cards and the host. 1: the cards start before a chunk's Engram rows are
  there and wait for each table where it is read. 2: a chunk of up to 2,048 rows is watched, not slept on: a thread takes 50 us to wake, five times a
  layer. 4: the CPU's part of a layer has a thread that stays. All three leave the same bits. Two more did not pay and are gone: such a chunk's rows from
  every card to every other at once and not round the ring (12 ms slower, more goes over the links two cards share), and a thread for each card's
  launches (the cards were not waiting for them).
- `FNX_DS41_BULK_CPU_US=141,65,22.5`: what an expert costs the CPU pool in a chunk of up to 512 rows (a fourth number is another limit), in us: its read
  from RAM at least, or a part and so much a row. With the first above 0 nothing is copied to the cards that RAM has no time for: an expert is read from there once whoever computes
  it. A short read then copies 116 experts to the first stage's cards and not 330, which had them wait for each other. Longer chunks are dealt out
  as before: 2,300 rows gained nothing by these prices, 64,000 took 8% longer.

  | about 190 rows behind 133,000, 19 reads a setting | ms | against before |
  |---|---:|---:|
  | without either | 632 | |
  | `QUICK=1`; `3`; `7` | 622; 620; 613 | -10; -12; -19, each ± 2 |
  | the prices | 559 | -73 ± 4 |
  | the prices and `QUICK=7`, the two that are gone on top | 539 | -93 ± 2 |

  The gate below, 30 turns of two agents, later and without those two: 626 ms before, 525 with the prices and `QUICK=7` (-16%).

  All settings read the same turns from the same state with the same experts in VRAM. The Engram rows were in the page cache already: a server waits 22 to
  25 ms for them, which `QUICK=1` saves on top. Logits after two forced texts read with both: every first choice that of a read in windows (451 of
  451), KL 7e-5 and 1e-3 on average, where the old ones have 2e-4 and 8e-4.
  With a fourth number of 1024, chunks of 513 to 1,024 rows go by the prices, too: 11.9% less for reads of so many tokens in the gate below (18 of 18 shorter,
  2026-12-24), nothing for shorter and longer ones, and as far from a read without the CPU as moved experts are. It passed, and is a value of this setting alone.
- `FNX_DS41_BULK_CPU_US_MID=0,80,10,4096` (off by default): the same prices for a read with more rows than that, up to 4,096, that is one chunk. The chunks of a longer prompt keep the prices
  above, whatever their size: two of them are on the links at once.
- `FNX_DS41_BULK_SPLIT_LOADS=1` (off by default): how many of a layer's cold experts are copied is weighed for a pool that has all, 77% or 60% of its time for the read, as others' windows leave it, and not for an idle one
  alone: up to six more or fewer, where that brings the weighed end 2% nearer, and never over 1% later for an idle pool. By the same three shares whatever goes on, so a read has the same split whoever else is there. For layers
  of 384 rows and more on four cards, and a read that has the pool to itself by the plan. Other experts on the CPU round differently: the gate below has to pass it.
- `FNX_DS41_BULK_ROW_LIST=1` (off by default): what the CPU computed of a layer goes into the rows by a list of those that have anything, made while the cards still compute, and not by a launch for each of the
  CPU's pieces and sockets that asks every row. The same bits. For chunks of up to 2,048 rows. `FNX_DS41_BULK_ROWS_ONCE=1`: by one launch that asks every row, to compare it with.
- `FNX_DS41_BULK_UNPACK=1`: a layer's Q8_0 matrices become fp16 one layer earlier, behind the present one's shared expert, while the cards wait for the host to
  deal out the picks. They lie behind the chunk's rows in arrays that have room for the longest one: all of them up to 512 rows, half at 2,048, none at 4,096.
  The same bits. Reads of 96 to 540 tokens behind 118,000 take 7.3 ms less on the mean, 640 to 1,100 tokens 9 to 14 (eight cards, 48 reads an arm,
  2026-12-24); a read of 118,000 tokens takes as long as before. Off by default; a server
  gets it only with the set in [ds41-window.md](ds41-window.md), "Kernels in another shape".
- `FNX_DS41_BULK_TIMING=1` says where the cards' and the host's time in a read goes, `2` a line a layer. `FNX_DS41_BULK_PICKS=FILE` writes every layer's
  picks and which experts were in VRAM, also of a read that is thrown away because a window beside it failed. `lanes_decode turns=` (`serve/ds41/turn_ids.py`) reads an agent's turns over and over, setting by setting.
- For measuring one setting against another on one load, beside whatever else is going on: `FNX_LAB_SET=1` lets the engine take the line `SET NAME=VALUE`, and
  `FNX_LAB_TURNS=40,NAME=VALUE+NAME=VALUE` (a value's commas as colons) has them hold for the second and third of every four times 40 seconds; the log says when. That goes for `FNX_DS41_BULK_...` and for
  `_READ_LINE_STAND_MS` and `_BESIDE_TO`. `serve/ds41/line_lab.sh`: three streams write and a prompt comes every three seconds, the same work in every phase. `serve/ds41/read_arms.sh`: reads alone.
- **What a change of how prompts are read has to pass**: `serve/ds41/read_gate.sh`. It reads up to where one of the model's replies begins, 50 times, 170 to 9,000
  rows: as the engine is, the same with some experts elsewhere, and with the change. All are held to a read with every cold expert on the cards
  (`FNX_DS41_BULK_COPY=2`: no row is rounded to 8 bits for the CPU), and the short ones to one in decode windows, over 32 tokens of the reply. A sum that is
  only rounded otherwise has to pass as well, or the gate is void. The rules are in `serve/ds41/read_gate.py`.
  The first run (28 turns behind 133,000 tokens, some 190 rows each): any two ways of reading are 0.0002 to 0.003 nat apart, the reply costs the same in all
  of them to 0.002, a lane is the same bits once its state has been put back, and the prices with `QUICK=7` pass. The longer reads have not run yet.
- **In the middle of a file that a tool answered with nothing can be judged.** Behind 124,000 tokens of an agent's conversation the model predicts such text
  badly and is sure of itself, 4 nats a token at an entropy of 1. There any two ways of reading are 0.7 to 0.9 nat apart, two that differ in the rounding of one
  sum as much as any, and none predicts the text better.

**What limits it.** The cold experts. In a read of 190 rows an expert has two rows and costs little more than its read from RAM, 167 us against 143 at 131 GB/s:
of the first stage's 401 ms with the settings above 312 are the CPU's, and RAM alone would need 284. What the cards do by themselves is 3 ms a layer: attention
1.1, what they send each other 1.2; the layers that search the whole context (2, 8, 14, 20, 24) take 1 to 6 more. With 4,000 rows it is the CPU's
arithmetic (63 us an expert and 28 a row) and the links. Stage 1 only has a prompt's last rows to do. Up to one chunk of rows the stages work one after the
other; two chunks at once are for long reads (2,300 rows as two: 29% slower).

**The experts that move** (`FNX_DS41_ADAPT=1`) take a quarter off that part: 389 ms of the pool's time a read where the placement of the load would need 536. What
holds them is that only residents with a copy in RAM may leave (`FNX_DS41_ADAPT_BACKED`, 32 a layer, 24 GB of copies): replayed on the recorded picks, 100
a layer leave 340 ms. Copied back to RAM as the newcomer goes up, any of them could leave, with room for a few on their way; not built yet. As many swaps as one
likes in the time between two turns, by today's rule, gain nothing more.

**The same answers.** Logits after a bulk read against windows: KL 9e-6 and 2e-5 on two forced texts (code, 2,048 and 13,600 tokens), the same
first token at all 128 places. Seven codes hidden in texts of 8,000, 16,000, 64,000 and 128,000 tokens are all found.

**`FNX_DS41_POOL_POSITIONS=N`** gives all lanes one store of compressed rows for N positions, taken by the page as a lane grows. Without it every lane
has room for a whole context: six of 131,072 tokens are 700 MB of each first-stage card, one is 117.

**Kept conversations.** A system prompt of 1,024 tokens and more is parked on its own, for the next conversation that starts with it. A state is saved
once a stage, not once a card: 135,822 tokens are 295 MB, parked in 186 ms and back in 57.

**`FNX_PROMPT_CHECKPOINT=1`** keeps the state where every prompt ends. Without it a conversation's checkpoints lie where its last messages begin, so a turn
whose reply comes back otherwise than it was written, cut short or rendered anew, has the whole last message read again, and that in two pieces
with many of the cold experts read twice. Nine turns of a recorded session at 48,000 to 60,000 tokens, their replies cut: 28.8 s of reading, by the same
run's own times 16 s from the prompts' ends in one piece. A turn whose reply comes back word for word loses nothing either way. With it a read in bulk
makes no stop at the last message: a client that changes that message has it and one reply read again. Not measured on the cards yet.

**`FNX_SHARED_CHECKPOINT=1`** (any model) serves agents that begin alike beyond the system message, with a project's instructions in the first message
for example. Without it a new one starts at the system message's end and reads the rest again, half a second for 1,000 tokens. With it the second such
conversation stops where it parts from the first, if that saves 1,024 tokens and nobody has answered yet; that beginning (up to 65,536 tokens) stays in the
conversation cache on its own, and the third starts there. The stop costs that one read some 0.3 s, by what other stops cost; not measured yet.

## A turn's first reply

- **`FNX_DS41_DRAFT_FIRST=1`**: the first window of a reply has drafts too, as the read has left the drafter its rows. Without it that window makes one
  token in the time of four, and other streams wait for it. Not measured yet.
- **`FNX_DS41_PROMPT_KEPT=1`**, read by the front end: DeepSeek's prompt is written by `front/ds41_prompt.py`, a message at a time and every one once. The
  template takes 0.2 ms a message: 144 ms a turn for a conversation of 680 short ones, before the engine has anything to read. The same prompt to
  the last character (`front/test_ds41_prompt.py`); what that module does not know, and any other template, is left to the template.
- Whatever the settings, a request's ids are written out in pieces kept from the turns before, and the engine reads its line in place: 134,000 ids
  took 35 ms and 24, and take 5 and 2 (on a build machine). `serve/ds41/front_time.py` times the front end with no engine behind it.

Why Maya's rate more than doubles on a long prompt (106 rows a second at 2,048 ids, 240 at 13,584): it hands the CPU 0.1% of the experts there and
streams them to the cards in large batches, by its own log. Its lead on the graded cases was partly the same kind: its cache followed the
five tasks, 62 tok/s on the first pass and 80 and 81 on the next two, while the CPU's share of its experts fell from 21% to 14%.

## Several streams

200 tokens a stream, all streams together, tok/s, one load of the six cards (`serve/ds41/streams.sh` has the older half of the arms). Where two runs were
made they are at most 0.7 apart.

| | 2, code | 2, prose | 3 |
|---|---|---|---|
| **experts stay**, one window for all, a graph for every split of its rows | 79.5 | 42.5 | 72.7 |
| ... one graph a row count | 92.6 | 46.3 | 86.2 |
| two groups, a window each, a graph for every split | 85.7 | 44.3 | 78.2 |
| ... one graph a row count | 98.2 | 47.5 | 89.4 |
| ... and `NEXT_FIRST` | 97.8 | 47.5 | 90.2 |
| **experts move**, one window for all | 102.0 | 61.3 | 95.2 |
| two groups | 100.7 | 59.1 | 98.6 |
| ... and `NEXT_FIRST` | 100.3 | 59.0 | 99.1 |
| ... and `FETCH` | 101.0 | 59.9 | 98.6 |
| ... and `DRAFT_FAST=2` | 107.3 | 63.1 | 101.1 |
| **at temperature 0.6**, experts move, one window for all, `FETCH`, `DRAFT_FAST=2` | 101.4 | 60.6 | 92.0 |
| two groups with all of them | 110.5 | 62.1 | 101.8 |

Another load, in which each group of rows can be compared with itself only:

| | 2, code | 2, prose | 3 |
|---|---|---|---|
| **experts stay**, two groups with all of them | 105.1 | 50.5 | 95.0 |
| **experts move** | 108.8 | 63.4 | 101.7 |
| **at temperature 0.6**, experts move, `DRAFT_FAST=1` | 105.5 | 58.4 | 93.9 |
| ... `DRAFT_FAST=2` | 113.4 | 62.5 | 97.2 |

Alone these streams make 80, 77, 58 and 33 tok/s with experts that stay. Six streams, one run each some days before: 80.0 and 70.7 in one window, 92.2 and
75.9 in two groups.

**Where the time goes.** With two groups the first stage's cards are in windows all the time: a window every 35 ms, and that long is its pass there. The second
stage waits for them half of the time. So what starts the second stage earlier (`NEXT_FIRST`) gains nothing here, and what takes work off the first does.
A pass is also longer beside another window than alone:

| ms of a pass with 4 rows, code, experts stay | alone | two groups |
|---|---|---|
| first stage, 27 layers and the drafter: its cards' own time, and waiting for the CPU | 16.6 + 8.0 | 21.1 + 14.0 |
| second stage, 13 layers | 9.0 + 5.1 | 8.9 + 9.2 |

The cards' part is the drafter, which works beside the other group's window on one of the first stage's cards. The rest is both stages asking one pool for
their cold experts: it computes two thirds of the time. And a window of 7 rows takes the first stage no longer than one of 4 beside a draft, which is why one
window for all comes so close.

`FNX_DS41_BUSY=1` says as much of any run: what each stage's cards did with the time and how long the pool computed, a line a run in the lab and one every
five seconds in the server's log.

- **`FNX_DS41_SERVER_PIPE=1`**: the server keeps two groups of streams going, one group's window on the second stage while the first works for the
  other, from two streams on and at any temperature.
- **`FNX_DS41_GRAPH_BY_ROWS=0`** goes back to a graph for every lane and every split of the rows between streams, recorded when it first comes up:
  12 to 16% of two and three code streams' speed, 7 or 8 of two prose streams', and up to 136 graphs of 9 MiB. By default one graph a row count serves them all,
  and the 32 there are get recorded as the engine starts.
- **`FNX_DS41_NEXT_FIRST=1`**: with two groups, the other one's window goes on to the second stage as soon as this one's draft is back. Without it
  that waits until this group's next window is launched and the experts to move are chosen, 3 to 4 ms in which the second stage stands still.
  The same tokens. No gain on six cards, whose first stage is the one that is full; it is for a second stage with the drafter and as much to do.
- **`FNX_DS41_NEXT_BEHIND=1`**: the other group's window goes on to the second stage right behind this one's draft, before the host has the draft's words. Needs `FNX_DS41_NEXT_FIRST=1`
  and `FNX_DS41_DRAFT_CARDS=1`. The same tokens. With four streams in two groups 0.24 ms less from window to window, of 18 (2026-12-25). Off by default.
- **`FNX_DS41_TOP_BEHIND=1`**: where a window's streams draw their words at a temperature and without penalties, each row's 64 best words are looked for behind the window and come with
  its results. Without it the host asks for them once it has seen the window's end, and the copies stand behind an expert on its way to that card. The same candidates. With four streams
  and experts that move 0.38 ms less from window to window, and with `_NEXT_BEHIND` 0.62 (2026-12-25). Off by default.
- **`FNX_DS41_CARD_DRAFT=1|2`**: the last stage doesn't wait for the host between a window and its draft. Its first card counts the window's kept words itself, from every card's 64 best words of each row and from
  the random numbers that the host is going to draw, and the draft behind the window begins from that count (`src/ds41_card_count.hpp`). So the other group's window can wait on that stage behind the draft: with 1 from its
  launch on, with 2 from the moment that the host sees the end of the window before it, while the draft still runs. The stage has no pause either way, but with 1 whoever waits for its cards to be through, as at the
  beginning and the end of a request, waits for two windows and not for one. The host settles a window as ever, and only its words go out; a draft that began from anything else is dropped and made again. The same tokens. (Where
  two words are equal to the last bit, zeros of two signs at the 64th place or a rounded `exp`, card and host may count differently; that costs a draft, and the log counts it: none of 13,484 in the lab.) From window to window, as
  served, with `=2` (2026-12-25): four streams 18.3 to 17.6 ms, six 24.8 to 24.0, two 16.3 to 15.7; with `=1` a little less is saved. Windows with penalties and windows beside a prompt
  that is read go the way they went. Needs `FNX_DS41_NEXT_FIRST=1` and `FNX_DS41_DRAFT_CARDS=1`; contains the two above for the windows it counts. An expert that a window's picks call
  for may change places one window later. The
  log's `ds41_card_draft_v1` says how many drafts were taken, how many the card had counted otherwise, and how many were of streams that had ended. `FNX_DS41_CARD_DRAFT_WRONG=N`, a lab's, makes every N-th count
  wrong. Off by default.
- **`FNX_DS41_FETCH=1`**: what a window and a draft get from the host is fetched by a kernel. A card takes copies from the host through one engine
  in their order, so those few hundred KB waited behind an expert on its way. 0 to 1%.
- **`FNX_DS41_DRAFT_FAST=2`**: a draft beside a window no longer walks its boundaries through one block, which makes it 9.5 ms and not 4.9. 6% for two streams
  in two groups, 3% for three; the window beside it gets 2 ms shorter. One window for all has nothing beside its draft and gains nothing.
- **`FNX_DS41_DRAFT_AHEAD=1`**: the drafter's matrices and its chain ask for all of a step's weights and rows before they add them up: a draft in 3.9 ms
  and not 4.7 for one stream, 5.3 and not 7.1 for two (eight cards, 2026-12-24, one load of a build that had #48's settings, too, and all of them on).
  The same drafts, bit for bit. Which of them a window takes may differ between several streams, since the planner counts what the last draft took. With
  experts held still and at temperature 0 that is the same text; experts that move are chosen by a window's rejected rows as well. Off by default.
- **`FNX_DS41_DRAFT_CARDS=1`**: the drafter's head and its chain of five steps run on all four cards of the last stage, each with its own words; behind every step the
  cards tell each other their best. The drafter's blocks stay on the first card. **The same drafts, bit for bit:** no sum goes over the cards, and the largest score
  wins wherever it lies, of equal ones the lowest word number, as on one card. **A draft takes 0.98 ms less for one stream, 1.11 for two, 1.40 for three** (eight
  cards, 2026-12-24, `serve/ds41/draft_cards.sh`): head and chain go from 1.43 to 0.47 ms, 1.60 to 0.52 and 2.03 to 0.64, of which the five comparisons are 0.08 to
  0.09. Whole windows take 1.0 to 1.5 ms less, which is 0.7 to 3.6% more tokens a second. As with `FNX_DS41_DRAFT_AHEAD`, which drafts a window takes may differ
  between several streams, since the planner counts what the last draft took. It keeps 52 MiB of each of the other three cards at the load, which costs the last
  stage a few experts, and needs `FNX_DS41_DRAFT_AHEAD=1` and `FNX_DS41_DRAFT_FAST`. A draft waits until all four cards are through with what came before it, and
  no kernel of it stands waiting for a card that still has other work. It is over when every card has said that it is through, with no error on any of them. A card
  that never comes ends the draft after some 10 s, one whose earlier work never ends after 30, and the engine with it. If a long read waits for that same card meanwhile,
  its worker goes on waiting, as without this setting, and the front end's watchdog ends the engine: after 120 s and what it allows the read. Off by default.
- **`FNX_DS41_SERVER_SLOTS=1`**: a stream stays in its slot. Without it one whose neighbour has ended leaves it, and stands still while the next
  prompt is read. `FNX_DS41_BULK_BESIDE` needs it to have anybody beside the read.
- **The planner's row prices** are DeepSeek's: 29 ms for a window of one row, 4.6 for each more, 7 past the sixth (Flash-Next's: 10.8, 1.5, 1.8). For
  one stream that makes no difference that shows: 2% faster over ten held-out prompts in one run, 4% slower in another, the same in a third.
  `FNX_DS41_BATCH_VERIFY_MS` sets others.

## What a server is safe for

**Six streams at once** (the lanes it is started with; further requests wait at the front end), **262,144 tokens in one conversation, and
`FNX_DS41_POOL_POSITIONS` tokens in all those that are on the cards**: 393,216 with `fast_serve`. Past that, conversations that wait for their next request
go to the host's memory (0.2 s for 140,000 tokens, 0.06 s back), then the stream that came last stops until there is room; a prompt that fits
nowhere is refused with a 503.

Seen in one run of twelve minutes on eight cards (24 December 2026): six agents, 983,040 positions, `--conversation-cache-mib 6144`. Towards its end the conversations had about 170,000 tokens
each and no longer fitted together. 60 times one was put away for another's pages, 85 came back, in 76 and 46 ms (medians), and none was read again: that cache never held more than 0.9 GB.

That is one run, and no promise. A conversation's state **may** have to be read again, all of it or a part: for example when the cache is full and this conversation is the one that is chosen to go
(`conversation cache: evicted N tokens` in the log; one of 170,000 tokens takes some 240 MB, so by calculation 6 GiB have room for about 25), after a read that failed or was interrupted, after
the engine has been started again, also when the front end stayed up, or when it has fewer than 1,024 tokens and its lane has been given to somebody else.

What requests need of the cards is taken before the first one: the K/V pages, the rings, the buffers, the sampler's among them, the kernels' code and the
graphs. The load then wants `FNX_DS41_RESERVE_MIB` (128; 16 at least) free on every card, or it ends and says which setting to change; the log has the
least each card had free since (`sfnx: VRAM free at its lowest`). Before that was so, a server with 244 MiB free after its load ran out at its 80th
graph, as a third long session began to write.

With other settings than `fast_serve`'s, graphs are still recorded while requests run, 25 to 50 ms and up to 9 MiB each:

- **with bulk reads off** (`FNX_DS41_BULK_ROWS=0`), or for a prompt under `FNX_DS41_BULK_LEAST`, and `FNX_DS41_PROMPT_ROWS=32`: one for a lane's windows of
  32 rows, of which three are kept (`FNX_GRAPH_SLOTS`);
- **with `FNX_DS41_GRAPH_BY_ROWS=0`**, or cards in one stage: one, and its tables, whenever a window's lanes and row counts come up that no kept graph has.

`FNX_DS41_HEADROOM_MIB` counts them all, and a load that leaves them too little is refused.

Should a card have no memory for a graph all the same, those used longest ago go, and at the worst a window runs without one, its kernels launched one by
one. The same tokens. That is the way back from one failure only: CUDA's out of memory as a recorded graph is made ready on a card
(`cudaGraphInstantiate`). Any other error while one is recorded, or no memory for the tables beside it, ends the engine as before.
`FNX_DS41_GRAPH_LIMIT=N` has it happen as if there were room for N graphs, on another card each time and never the first, so that some have theirs already.
With room for none two streams lose a quarter of their speed; with room for four, which are recorded over and over, up to a third.

## Which cores do what

Two sockets of 18 cores with two threads each; CPUs 36 to 71 are the second threads of 0 to 35.

| CPUs | |
|---|---|
| 0-16 and 18-34 | the pool that computes cold experts, 17 pinned threads a socket; the thread that takes the cards' requests is the one on 0 |
| 17 and 35, with their second threads 53 and 71 | left free by the pool, for everything else |

The process has some twenty threads more (stage launches, Engram readers, the driver's, the front end's), which nothing pins: they may land on
the pool's cores. `FNX_DS41_HOST_CPUS=17,35,53,71` keeps the engine's on the free ones and `FRONT_CPUS` of `serve_ab.py` the front end's. It
makes no difference: over five prompts, twice, the same windows are 0.5 ms shorter to 0.5 ms longer, and spread as widely. Both threads of every core in the pool, 36 a socket, computed a read's experts 9 to 14% faster in the
pool's own benchmark; they are not used, since that leaves the engine no core at all.

## What the settings do

- **`FNX_DS41_RING=1`**: a stage's ring sums without a system fence for every 8-byte word. The same bits. `2` lets every card write to every
  peer; it is slower from two rows on. `3`, and seven more settings that shorten a window on the cards: [ds41-window.md](ds41-window.md).
- **`FNX_DS41_ATTN_FAST=1`**: the one key-value row a token shares between 64 heads is decoded once for eight of them, and the indexer's
  scores are integer dot products. Sums are taken in another order, so logits move by rounding. How much: about as far as the old kernels'
  own logits move when some experts change places between card and CPU (KL over 64 tokens 5e-4 against 6e-4, 1.7e-3 against 0.8e-3, 2.1e-3
  against 3.3e-3 on three texts), and no further from the CPU reference than they were (2.7e-4 both; 1.2e-3 against 1.1e-3). Greedy answers
  part where two tokens are nearly level: `import` and `from` as a program's first word, 0.4 apart, swap with the placement alone.
- **`FNX_DS41_ATTN_MMA=1`** (with `_ATTN_FAST`): the same attention on the tensor cores, rows and queries as fp16: 61 to 21 us at six rows. As close
  to the CPU reference: KL 1.3e-3 against 1.1e-3 without it, and 3.0e-4 against 4.4e-4.
- **`FNX_DS41_TOP_FAST=1`**: the picks of compressed rows. A list of more than 8,192 is thinned by its scores first, a shorter one sorted in one
  pass: 7,424 to 55 us at 133,000 tokens. The same picks.
- **`FNX_DS41_DENSE_FAST=1`**: the projections whose inputs are ready together share a launch. The same bits.
- **`FNX_DS41_MX_SPLIT=1`**: the experts in VRAM as two planes, codes and scales: 1.5 times the speed at 5-6 rows, 1.8 at 16. The same bits.
  Needs the full CPU pool, and not `FNX_TIER_ADMIT=1`.
- **`FNX_DS41_DRAFT_FAST=1`**: DSpark's pass uses its whole card when no window is in flight: 9.5 to 4.6 ms.
- **`FNX_DS41_SUM_FIRST=1`**: the cards sum their own experts while the CPU still computes; then each adds the CPU's part.
- **`FNX_DS41_ANSWER_SHARE=1`**: in windows of three rows and more, on a stage of four cards, each adds the CPU's part to the quarter of the sum that it makes for all, and so takes a quarter
  of the CPU's answer over its line to the host, not all of it. One launch for two. The same bits. With four streams 0.09 ms less from window to window, the mean of six
  runs (2026-12-25). Needs `_SUM_FIRST`, `FNX_DS41_RING=3` and `FNX_DS41_WITNESS_APART=1`. Off by default.
- **`FNX_DS41_WARM=K`** (0 to 8; 3 is best here): while the cards compute a layer's attention, RAM is idle; the K cold experts the next
  request will likely ask for are read into the CPUs' L3 then. A wrong guess costs nothing else.
- **`FNX_DS41_HINT=1|2`** (with `_WARM`): the guesses come from the next layer's router, run over this layer's rows on the stage's first card
  while it waits for the CPU; 2 rescales the rows by the two layers' norms and is no better.
- **`FNX_DS41_ADAPT=1`**: experts move between VRAM and the CPU while windows run, `FNX_DS41_ADAPT_SWAPS` (16) at once: a session uses few of
  the experts, and not the ones another session does. Only residents that also stayed in RAM may leave (`FNX_DS41_ADAPT_BACKED`, 32 a layer, 24 GB), so
  a swap is an upload and nothing is copied back. A stage's uploads start when the window has left it. A newcomer needs half as much heat again as the one it replaces, and `FNX_DS41_ADAPT_LEAD` (1) more. An engine may move
  fewer at once than its load left free slots for: one load compares the two settings, and the lab says how many moved a window. The same requests in the
  same order give the same tokens, but a request can answer otherwise after other traffic: the experts on the CPU round differently. And with two groups of
  streams it depends on which window ends first before which one an expert moves: two runs of one setting parted at token 133.

  | two streams, two groups, six cards | experts a window on the CPU | that moved | code | prose |
  |---|---|---|---|---|
  | none moves | 196 | 0 | 105 | 51 |
  | 16 at once, lead 1 | 117 | 10 | 105 | 64 |
  | 32 at once, lead 3 | 122 | 9 | 104 | 66 |
  | 16, lead 1, 48 may leave (`_BACKED`, 12 GB more) | 112 | 11 | 104 | 66 |
  | 32, lead 3, 48 may leave | 112 | 10 | 101 | 66 |

  (tok/s to 5%: with other experts on the cards a stream writes something else.) One that moves costs the first stage's cards 0.5 ms and the second's 0.3, what
  they compute for it included, and takes 1.4 ms off each stage's wait for the CPU.
- **`FNX_DS41_PIN=1`**: the CPU's experts are page-locked for the cards, so that what moves is copied from where it lies. A bulk read that
  copies experts has it done anyway. About 190 GB; a load takes 302 s.
- **`FNX_CPU_POOL_MIX=2`**: two experts take turns in the pool, one with many rows beside one with few. 1 to 9% off a chunk's calls in the
  pool's benchmark. The same bits.
- **`FNX_DS41_COMPACT=1`**: window buffers are counted instead of reserved for 4,096-row prompts, and the room goes to experts: 5,304 in VRAM
  on six cards, not 4,624. `FNX_DS41_HEADROOM_MIB` (1,024) is left on every card for the driver, the graphs (9 MiB each on a card with 27 layers)
  and the slots of the experts that move. A load that leaves too little is refused.
- **`FNX_DS41_ENGRAM_AHEAD=1`**: every Engram row of a window is asked for before any is read. New text cost 7-9 ms a window to launch, now 1-2.5.
- **`FNX_DS41_ARENA_BIND=1`**: the CPU's experts stay on their own socket. Preferred only, 3 to 12% of one half went to the other while the
  page cache was full.
- **`FNX_DS41_LOAD_THREADS=24`**: a load takes 210-245 s, not 430-570.
- **`FNX_PAR_LAUNCH=1`**: the cards of a stage are launched at once: 0.6 ms a window at most.
- **`FNX_DS41_SHORT_JOBS=1`** (off): a bulk read's expert jobs of up to 8 and up to 16 rows in kernels of their own (`src/ds41_moe_short.cuh`), the same bits. The
  usual one works out 32 rows x 32 tokens a warp, however few tokens there are, and in a read of 96 rows 79% of the jobs in VRAM have up to 8, at 160 69%, at 512 40%, at 1,024 24%. 60 jobs on a slice of 26
  blocks, gate, up and down: 1,452 to 828 us at one row, 1,499 to 891 at eight. Whole reads on eight cards, off / on / on / off on one load (2026-12-24): 96 rows 3.5% less, 128 3.2, 190 6.4, 240 4.3, 512 1.9; 48 rows and
  540 to 1,100 within 1.5% either way, 118,000 tokens in chunks of 4,096 the same. An idea of Astra 6.3's.

## Tried, and not here

- **Experts sent to the cards before a layer's picks are known**, by the prompt's picks so far: 1,497, 1,513 and 1,540 rows/s at 16, 24 and 32 a layer,
  1,534 without. The links are busy with what the picks ask for.
- **A bulk read's sums as fp32** (`FNX_DS41_BULK_SUM32=1`): 4% slower than fp16.
- **Fewer blocks an SM for the bulk read's experts**, three and not four for gate and up: 2% less for jobs of one row, 7% for eight, nothing at 64. **Their weights by whole lines** of 128 bytes instead of 32 at
  a time: slower there, as a block then needs so many registers that three fit. (For the short jobs' kernel both were needed: with the nine blocks that fit, gate and up took 1,535 us and not 586.)
- **RAM asked for further ahead in the pool's loops**, 512 to 8,192 bytes: no difference.
- **A guess of the next experts for each stage** (`FNX_DS41_WARM` has one for both, and one stage's takes the place of the other's): 107.3 tok/s for two code
  streams and 107.7 without, 63.3 and 63.5 for prose. The pool was as busy.
- **All the CPU's experts on huge pages**: a seventh of them finds none at a load. With all of them on small pages a call takes 0.5 to 1% longer for one row or
  two and 2 to 4% for four.
