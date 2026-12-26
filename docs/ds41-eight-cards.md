# DeepSeek V4.1 Flash on eight V100s

What `serve/ds41/first_hour8.sh` showed on 2026-12-23, step by step. Two V100s of 32 GB and two of 16 on each socket, 20 layers on each side (`FNX_STAGES=0-3:0-20,4-7:20-40`), the drafter on card 4,
engine 5c41e89 (#44) compiled for eight cards, 786,432 K/V positions, `vm.compaction_proactiveness=0`. How the figures are made: [ds41-bench.md](ds41-bench.md).

## The cards

The two new 32 GB cards passed the acceptance test: 240 memory patterns over 29.9 GiB without an error, half a minute of matrix products checked against the CPU at 87.2 and 86.6 TFLOPS (an old 32 GB card: 88.1),
13.1 GB/s from the card, 62 C at the peak. All kernel tests of the engine pass on all eight.

The load takes 225 to 230 s. **8,288 of the 15,360 experts stay on the cards (4,351 and 3,937), 54%, against 34% on six.** Least free memory: 396 MiB, on card 0.

## Agents at 133,000 tokens, plain engine

At equal work (`agent_arms.py`: the same reply length and tool answers for both; six cards with 27 + 13 layers):

| | Six cards | Eight cards, 20 + 20 | Difference |
|---|---|---|---|
| Two agents, turns an hour | 1,195 (three loads) | 1,463 (one load) | **+22% (+9 to +39)** |
| Three agents, turns an hour | 1,224 (one load) | 1,470 (one load) | +20% (-7 to +55) |
| First word, two agents, mean | 1.18 s | 0.95 s | |
| 133,000 tokens read | 70 s | 46 to 56 s | |

Tokens a second (86 and 102 together on eight cards, 46 and 55 on six) say much more than that and are wrong here: the replies happened to be 280 tokens long in the new run and about 100 in the old one. The
texts differ too, and with them how well they can be drafted and how much there is to read; the runs on six cards wrote no line a window, so the others' reads can't be counted here as they are below, and the ranges are
too narrow. The same texts on both are the labs' business.

What the stages do, percent of the time (first stage, second stage; a wait inside a sum across the cards counts as computing):

| | Computes | Waits for the CPU | Drafts | Waits for the other stage | Idle |
|---|---|---|---|---|---|
| Two agents | 48, 45 | 12, 9 | 0, 14 | 18, 23 | 22, 10 |
| Three agents | 48, 44 | 15, 11 | 0, 15 | 18, 23 | 19, 7 |
| Six cards, two agents | 38, 17 | 29, 15 | 2, 0 | 19, 54 | 12, 15 |

A request is running for each agent nearly all the time (1.95 of 2 on the mean, 2.92 of 3), so what is idle is not the agents' pauses. A stream has one window on its way at a time; two of them over two equal stages keep a
stage busy about two thirds of the time as a rule of thumb, and 60 and 68% were measured (computing, waiting for the CPU's experts, drafting). More than that takes more streams, or windows that begin before the last one's
verdict.

## Which profile is served: four arms

The same agents on four loads: **plain**; **256** and **1024**, the profile meant for serving, in which a read of at least so many new tokens shares the cards with those who write; and **quick**, plain with only the three switches
that shorten a window's and a draft's own way (`FNX_DS41_NEXT_FIRST=1`, `FNX_DS41_DRAFT_FAST=2`, `FNX_DS41_FETCH=1`; none of them changes what is computed). The sharing arms have those three too, so what they are better than quick by is
the sharing and its give-way rule. No memory storm in any phase.

Turns an hour at equal work, by all the engine did in the phase (`window_rate.py --arms`: others' reads and the rows a window carries allowed for). 256-again is the same profile on a second load, on a build with the kernels' set
compiled in and switched off, with equal reads for every agent (`--even`):

Two agents, a turn of 77 windows and 418 new tokens, 3.79 rows a window; one row more costs 3.7 windows a second

| | Stretches of 5 s | Windows a second | Tokens read a second | Rows a window | Turns an hour at equal work (95%) | Against the first | First word: 19 in 20 within, the longest |
|---|---|---|---|---|---|---|---|
| plain | 30 | 26.7 | 149 | 3.66 | 1244 (1221 to 1269) | - | 2.6, 3.1 s |
| quick | 39 | 26.6 | 190 | 3.92 | 1369 (1335 to 1403) | +10% (+7 to +14) | 2.9, 4.2 s |
| 256 | 38 | 32.7 | 140 | 3.50 | 1422 (1387 to 1447) | +14% (+11 to +17) | 2.0, 2.6 s |
| 256-again | 27 | 25.4 | 228 | 4.18 | 1367 (1343 to 1389) | +10% (+7 to +13) | 2.1, 2.5 s |
| 1024 | 32 | 28.9 | 199 | 3.75 | 1426 (1389 to 1454) | +15% (+11 to +18) | 2.2, 2.9 s |

Three agents, a turn of 76 windows and 300 new tokens, 3.49 rows a window; one row more costs 7.6 windows a second

| | Stretches of 5 s | Windows a second | Tokens read a second | Rows a window | Turns an hour at equal work (95%) | Against the first | First word: 19 in 20 within, the longest |
|---|---|---|---|---|---|---|---|
| plain | 51 | 33.1 | 146 | 3.40 | 1585 (1546 to 1621) | - | 2.6, 3.3 s |
| quick | 39 | 35.7 | 134 | 3.37 | 1644 (1610 to 1675) | +4% (+1 to +7) | 2.0, 4.3 s |
| 256 | 49 | 37.0 | 112 | 3.42 | 1671 (1637 to 1700) | +5% (+3 to +9) | 2.6, 3.5 s |
| 256-again | 30 | 26.7 | 246 | 3.98 | 1627 (1577 to 1661) | +3% (-1 to +6) | 2.9, 3.9 s |
| 1024 | 41 | 37.2 | 120 | 3.44 | 1680 (1611 to 1733) | +6% (+1 to +10) | 2.1, 4.0 s |

The same from the clients' records alone, by tokens written (`--tokens`), against plain: two agents quick +15% (+8 to +22), 256 +14% (+8 to +19), 256-again +13% (+8 to +17), 1024 +15% (+10 to +19); three quick +5% (+0 to +9), 256 +7% (+3 to +12), 256-again +3% (-1 to +8), 1024 +6% (+1 to +12).
**Two loads of one profile are up to 4% apart:** so much one load can be off by, and it is in none of the ranges.

| Run | Long read alone, tokens a second | Beside two agents: first word, tokens a second | Turns those two finish in that time, their first word at the median and at its longest | Experts on the cards | Least free, MiB, card by card | Cards in use, two and three agents |
|---|---|---|---|---|---|---|
| plain | 2432, 2560 | 47 s, 2440 | 1, 1.0 s, the longest 48 | 4351 + 3937 | 394 / 450 / 1668 / 1668 / 1250 / 432 / 996 / 996 | 72%, 71% |
| quick | 2417, 2552 | 64 s, 1778 | 2, 1.3 s, the longest 61 | 4351 + 3937 | 394 / 450 / 1668 / 1668 / 1250 / 432 / 996 / 996 | 72%, 78% |
| 256 | 2443, 2557 | 126 s, 907 | 26, 2.0 s, the longest 4 | 4351 + 3937 | 394 / 450 / 1668 / 1668 / 1250 / 432 / 996 / 996 | 80%, 77% |
| 1024 | 2445, 2558 | 117 s, 975 | 18, 1.9 s, the longest 4 | 4351 + 3937 | 394 / 450 / 1668 / 1668 / 1250 / 432 / 996 / 996 | 79%, 77% |

What each stage did (first, second), % of the time:

| | Compute | Wait-cpu | Draft | Wait-other-stage | Idle | CPU pool |
|---|---|---|---|---|---|---|
| two, plain | 48, 45 | 12, 9 | 0, 14 | 18, 23 | 22, 10 | 35 |
| two, quick | 49, 46 | 12, 8 | 0, 13 | 22, 26 | 16, 6 | 36 |
| two, 256 | 54, 51 | 12, 9 | 0, 17 | 17, 18 | 17, 5 | 37 |
| two, 1024 | 51, 49 | 13, 8 | 0, 15 | 19, 23 | 16, 5 | 38 |
| three, plain | 48, 44 | 15, 11 | 0, 15 | 18, 23 | 19, 7 | 42 |
| three, quick | 51, 47 | 15, 10 | 0, 16 | 19, 23 | 15, 4 | 43 |
| three, 256 | 52, 49 | 16, 11 | 0, 16 | 19, 21 | 14, 4 | 44 |
| three, 1024 | 52, 49 | 15, 10 | 0, 17 | 17, 20 | 15, 4 | 44 |

**Served: sharing from 256 tokens.**

- **The faster host work alone brings all of the gain at ordinary work,** 10 to 15% with two agents and 4 to 5% with three. The bottleneck study had predicted 7 and 3% before the arm ran, by replaying plain's turns.
- **Sharing adds nothing to that,** whether from 256 or from 1,024 tokens: the four arms that have the fast switches lie within 4% of each other.
- **What sharing changes is who waits.** When a new conversation of 133,000 tokens arrives, the two at work wait up to 48 s (plain) or 61 s (quick) for a first word, and 4 s with sharing; its own first word comes after 126 s instead
  of 47. The work done is the same: the two finish 26 turns in those 126 s; without sharing one in the first 47 s and, at their usual rate, 25 in the rest. Alone, a long read is as fast in every arm.
- **That nobody stands still is the give-way rule's doing, not the sharing's.** The sharing arms also have the newer rule (`giveway_new_tokens`: a long read lets shorter ones past). Quick with that rule alone, on a load of its own: the others wait
  5 s at most, and the newcomer 168 s. Sharing on top of it brings the newcomer's wait down to 126 s and gets about a tenth more work done meanwhile (windows, short reads and the long one put together).

The replay also puts another cut between the stages within 1% of 20 + 20, so none was tried: that holds until the draft is moved or gets faster.

## Does more load fill the cards? Two to six agents

Sharing from 256 tokens throughout. Two and three agents are the arm above (786,432 positions); four, five and six worked at once for 130 seconds each on another load with 983,040 positions, all with 133,000 tokens and more.

| | Stretches of 5 s | Windows a second | Tokens read a second | Rows a window | Turns an hour at equal work (95%) | Against the first | First word: 19 in 20 within, the longest | One agent's turn, s | By tokens, against the first |
|---|---|---|---|---|---|---|---|---|---|
| two | 38 | 32.7 | 140 | 3.50 | 1609 (1555 to 1647) | - | 2.0, 2.6 s | 4.5 | - |
| three | 49 | 37.0 | 112 | 3.42 | 1700 (1670 to 1727) | +6% (+3 to +10) | 2.6, 3.5 s | 6.4 | +9% (+5 to +15) |
| four | 21 | 28.6 | 281 | 3.80 | 1769 (1562 to 1896) | +10% (-3 to +19) | 4.2, 7.0 s | 8.1 | +16% (+8 to +23) |
| five | 21 | 29.8 | 247 | 4.14 | 1868 (1826 to 1910) | +16% (+12 to +21) | 4.1, 6.6 s | 9.6 | +24% (+20 to +30) |
| six | 20 | 29.4 | 298 | 3.96 | 1854 (1623 to 1949) | +15% (+1 to +23) | 6.6, 13.2 s | 11.7 | +25% (+18 to +33) |

| | Compute | Wait-cpu | Draft | Wait-other-stage | Idle | CPU pool |
|---|---|---|---|---|---|---|
| two | 54, 51 | 12, 9 | 0, 17 | 17, 18 | 17, 5 | 37 |
| three | 52, 49 | 16, 11 | 0, 16 | 19, 21 | 14, 4 | 44 |
| four | 49, 46 | 16, 16 | 0, 10 | 26, 25 | 8, 3 | 46 |
| five | 49, 46 | 16, 15 | 0, 10 | 26, 25 | 9, 3 | 48 |
| six | 47, 44 | 17, 18 | 0, 9 | 29, 27 | 7, 3 | 49 |

**More load does not fill the cards.** Six agents get 15 to 25% more done in all than two, three times as many; every further one mostly makes the others wait: one agent's turn grows from 4.5 to 11.7 s, the longest wait for a
first word from 2.6 to 13.2 s. The stages even compute a little less, and nvidia-smi sees the cards in use 70 to 73% of the time with four to six agents, 77 to 80% with two and three.

**The reads stand in line.** Somebody's prompt is being read 54 to 63% of the time with four to six agents, 22 to 25% with two and three. A read of under 256 tokens takes 0.3 s, but waits 0.2 s before it with two agents, 1.2 with
four and 3.0 with six. A short read keeps one stage busy at a time, so the stages wait for each other more the more agents there are. What would help is the next read beginning in the first stage while the last one is in the second:
of the 1.0 s that a request waits before its own read with four agents, 0.7 s go by while somebody else's is read (six: 1.3 of 2.6 s). Reading all waiting prompts in one pass would save only 13 to 18% of the reading time: 64% of the reads find
nobody else waiting with four agents, 41% with six.

**Medium reads starve with six agents.** A read gives way to every shorter one that waits, however often (`giveway_new_tokens`, `giveway_times: 100`). With six agents 10 of 86 reads had done so; they had some 1,300 tokens to read, waited 7.5 s on the
mean and 13.2 s at the longest, and all four of the slowest one in twenty were such reads. The longest let nine others past, among them reads of 1,233 and 644 tokens. The rule is there for long reads, and those still need it; it should
only let clearly shorter ones past, or end after a few seconds. (The server reports such a read as one new token and the rest as cached.)

**Room:** with 983,040 positions nobody was refused, parked or paused for want of pages, not even with six agents. That costs 25 experts on the cards (4,335 and 3,928).

Four to six had about twice as much to read a second as two and three (247 to 298 tokens against 112 and 140), and ran on another load, so the ranges are wide.

## The kernels' approved set (#48), served

`FNX_DS41_WINDOW_FAST=1`, `FNX_DS41_RING=3` against neither, on one build (#44 + #48), sharing from 256 tokens, equal reads for every agent, one load each (`arm 256`, `arm kernels`):

| Turns an hour at equal work | Without | With #48 | Difference by windows | By the clients' tokens |
|---|---|---|---|---|
| Two agents | 1,935 | 2,057 | **+6% (+1 to +11)** | +6% (+2 to +10) |
| Three agents | 2,905 | 3,023 | **+4% (0 to +8)** | +6% (+3 to +10) |
| Longest wait for a first word, two and three | 2.5, 3.9 s | 2.4, 5.2 s | | |

It is faster in the server too; by how much one load can't say (two loads of one profile are up to 4% apart). The lab had 6 to 14%: the set shortens windows, not reads nor what the stages wait for each other. The least free card memory
falls from 390 to 364 MiB.

**With the kernels agent's second package on top** (`arm package`: `FNX_DS41_WITNESS_APART`, `_SHARED_PLANES`, `_LOADS_FIRST`, `_WEIGHTS_ONCE`, `_SHARE_ONE`, `_LEAN_ATTENTION`, `_DRAFT_AHEAD`), a third load of the same build, all three
held against the first:

| Turns an hour at equal work against neither | Two agents: by windows, by the clients' tokens | Three agents |
|---|---|---|
| #48 | +7% (+2 to +11), +6% (+2 to +10) | +5% (+1 to +9), +6% (+2 to +10) |
| #48 and the package | **+10% (+7 to +13), +14% (+7 to +20)** | **+15% (+12 to +18), +17% (+15 to +20)** |

The longest wait is 2.4 s with two and 6.5 s with three agents (one turn; 19 in 20 within 2.8 s). The stages compute 46 and 44% of the time then and wait for each other 25 and 29%: faster kernels meet the reads and the hand-over between
the stages.

**With four and six agents** (`room` with the three profiles, equal reads, one load each, 983,040 positions; w46-serve8, whose window witness has a known fault after the tags begin again, so for speed only), each against today at the same work:

| Agents | #48: by windows, by the clients' tokens | #48 and the package |
|---|---|---|
| 2 | +7% (+2 to +11), +6% | **+10% (+7 to +13), +14%** |
| 3 | +5% (+1 to +9), +6% | **+15% (+12 to +18), +17%** |
| 4 | +4% (0 to +9), +4% | **+8% (+4 to +13), +7%** |
| 6 | +5% (+1 to +11), +3% | +4% (0 to +9), +1% |

Turns an hour of all agents together, all twelve cases at one common turn (41 windows and 336 new tokens; shorter than the one of the table of two to six agents above): today 2,413, 2,454, 2,616, 2,806 with two, three, four and six; #48 2,432, 2,588,
2,755, 2,964; the package 2,698, 2,792, 2,861, 2,929.

First words, 19 in 20 within and the longest, seconds: today 2.1, 2.5 / 3.1, 3.9 / 3.5, 6.1 / 4.7, 9.3; #48 2.2, 2.4 / 3.2, 5.2 / 3.8, 5.4 / 5.2, 8.1; the package 2.2, 2.4 / 2.9, 6.5 / 4.0, 6.1 / 5.3, 9.1. They neither grow nor shrink with the
kernels: a read waits for the one before it.

**The gain fades with the agents because the cards then wait for the CPU:** with six the first stage computes 43% of the time instead of 48 and waits 22% for the CPU instead of 18, the second 41 for 46 and 18 for 16; the CPU pool is busy 53% of the
time (49). Two loads of the same profile agree within 2% on the turns with four and six agents; their waits do not (19 in 20 within 6.6 s in one, 4.7 in the other, the longest 13.2 and 9.3).

## Another starting placement: own2 (#64)

`placement8.sh` on 5c41e89, four loads in the order today, own2, own2, today; two streams in two groups write seven pairs of texts (thinking, prose, code, tool calls). Time between two windows, own2 against the file served until now:

| | Difference | Range over the pairs |
|---|---|---|
| Experts stay where the load put them | -8.7% (+-2.4) | -15.7 to -1.4% |
| From the start, experts move | **-3.7% (+-2.0)** | -12.6 to +4.5% |
| After the other texts | **-2.2% (+-1.5)** | -9.5 to +1.5% |

The CPU is asked for 17 to 27% fewer experts a window from the start (both stages together: thinking 58.5 to 46.9, prose 51.1 to 37.3, code 48.5 to 36.3, calls 75.1 to 62.7). Code gains no time, for there the CPU was hardly waited for. Two loads of one start ask for exactly the same experts and agree within
0.6% in time: this lab is exact to well under one percent, a served load only to about 4%.

Served (`arm 256`, two and three agents, one load against two with today's file): turns an hour level (two agents +1% by windows and -2% by tokens, three +1% and 0%); 147 of 147 tool calls right, 91 of 91 files asked for exist, 304 of 307 names in the replies stand in the
conversation; the first stage waits for the CPU 9% of the time instead of 12 to 16, the pool is busy 30 to 34% instead of 37 to 44; a new conversation of 133,000 tokens is read 2 to 4% faster.

**The agent benchmark flatters own2** (seen by Opus's third pass, 24 December): two of the file's sources are agent conversations with the benchmark's own tasks a and b on the same repository, and four of six agents play those. Replayed on them own2 asks the CPU for 25 to 34% fewer experts than the
old file; made without the agents' conversations it would ask for 8 to 23% more. On texts that were in no file the lab above measured 17 to 27% fewer. So a served figure with own2 holds for this benchmark; comparisons of two arms that both have it stay fair, and DeepSeek's half against Qwen
below ran with the old file. A set from another repository is to show what remains for other work.

**On tasks it has never seen** (24 December, 15:10; a set built the same way from another repository, `agent_bench.py --set`, the night's winners on, one load each: `1224-144330-arm8-omni-own2`, `1224-145558-arm8-omni-old`): against the old file +6% turns an hour (2 to 16) with two agents and +9% (5 to 14) with six
by windows, -3% (-11 to +11) and +4% (-5 to +14) by the agents' turns. The rule written before the runs would have taken it out at more than 4% fewer by both counts. It has 93% of the experts these tasks ask for on the cards, the old file 91%; with six agents the stages wait for the CPU 19 and 18% of the time instead
of 26 and 23%. These are coding agents again; other kinds of work are not tested by it.

## Against Qwen Flash-Next on the same eight cards

24 December 2026, `agent_bench.py --turns 15 --secs 130 --even --most 4000`, both with their six conversations in one pool. DeepSeek: the kernels' package, effort high, 20 + 20 (`1224-044925-arm8-package`). Qwen: 26 + 22 layers,
effort medium, as it is served; on Polyglot its medium does as well as its high (`1224-073623-qwen8-model`). **The sessions are built by us from this engine's own source files** (`agent_set.py`: a coding agent that reads the
repository for three tasks, with made-up thoughts; four to six play the same three from another place on), none is a captured one. They consist of reading and explaining, with short turns; long writing of new code is not in them.

| | Two agents: DeepSeek | Qwen | Three: DeepSeek | Qwen | Six: DeepSeek | Qwen |
|---|---|---|---|---|---|---|
| Turns an hour as run | 1,520 | 5,020 | 1,980 | 5,460 | 2,910 | 6,190 |
| Tokens written a turn | 279 | 72 | 231 | 92 | 145 | 86 |
| **Turns an hour with equal turns** (150 written, 350 read) | 2,210 | 3,520 | 2,480 | 4,620 | 2,360 | 4,640 |
| Qwen ahead (95%) | | +59% (41 to 70) | | +86% (61 to 97) | | +96% (62 to 108) |
| A turn, s: median, 19 in 20 | 2.4, 22.9 | 1.3, 2.1 | 4.1, 10.8 | 1.3, 3.2 | 6.4, 10.7 | 2.3, 5.5 |
| First word, s: median, 19 in 20, longest | 0.5, 2.4, 2.7 | 0.6, 1.1, 1.4 | 1.2, 3.1, 3.9 | 0.7, 1.5, 2.2 | 2.1, 5.5, 6.9 | 1.0, 2.8, 5.2 |
| An agent's writing, tokens/s, median | 85 | 109 | 62 | 99 | 31 | 50 |
| Longest pause inside a reply, s | 0.5 | 0.6 | 0.6 | 0.9 | 0.9 | 1.6 |
| Cards in use (nvidia-smi, mean of eight) | 79% | 51% | 76% | 49% | 68% | 48% |
| Calls right | 36 of 36 | 60 of 60 | 76 of 76 | 82 of 82 | 106 of 106 | 225 of 225 |

- **A new conversation** of 114,000 tokens is read in 45 s by DeepSeek (2,560 a second) and in 19 s by Qwen (6,070).
- **DeepSeek's stages** compute 47 and 46% of the time with two agents, 48 and 44% with three, 42 and 40% with six; they wait for the CPU 18 and 13, 20 and 15, 23 and 19%. Its experts don't all fit the cards; Qwen's do.
- Equal turns are reckoned turn by turn (`turns_equal.py`): the first word's time, the writing, and how long others' reads hold it up (675 ms for a read of 350 tokens with DeepSeek, 276 with Qwen). At each arm's own mean turn it
  gives back the counted turns within 6%.
- Qwen's agents had done their 30 turns after 43 and 62 s with two and three of them, so those two leads are rougher than the one with six. `--timed` lets them go on for `--secs`.
- With six agents the front end encoded every prompt anew, 0.2 s a turn, for both: it kept the ids of four prompts only. #78 mends that.

### Once more in the afternoon, both at their best

24 December 2026, 16:24 to 17:19, `--turns 15 --secs 130 --even --most 4000 --timed`, one load for each model and set of tasks. DeepSeek: all-3-8615b020 with everything that had passed by then (the kernels' package, own2, the night's winners without `FNX_DS41_ANSWER_SUM`, the hand-over of reads in place of
`FNX_DS41_ADAPT_PAUSE`; 1,179,648 positions), effort high (`1224-164528-arm8-best`, `1224-170244-arm8-best-omni`). Qwen: its newest tree, 26 + 22 layers, effort medium (`1224-162433-qwen8-best`, `1224-163515-qwen8-best-omni`). The second set is built the same way from another repository, which DeepSeek's start file has
never seen. `best_table.py`, `turns_equal.py`:

| | Usual tasks: DeepSeek | Qwen | Another repository: DeepSeek | Qwen |
|---|---|---|---|---|
| **Turns an hour with equal turns** (150 written, 350 read), two agents | 2,712 | 3,410 (+26%, 19 to 43) | 2,546 | 4,112 (+61%, 54 to 69) |
| Four agents | 3,248 | 4,654 (+43%, 37 to 65) | 2,924 | 4,915 (+68%, 50 to 79) |
| Six agents | 3,413 | 4,937 (+45%, 20 to 67) | 3,133 | 4,915 (+57%, 35 to 64) |
| The same as tokens/s a stream with its waits: two, four, six | 56, 34, 24 | 71, 48, 34 | 53, 30, 22 | 86, 51, 34 |
| Tokens/s a stream as it ran: one, two, four, six | 85, 57, 37, 23 | 99, 47, 40, 32 | 99, 58, 34, 25 | 114, 90, 59, 38 |
| First word, s: 19 in 20 within, two, four, six | 1.9, 2.2, 3.2 | 0.9, 1.2, 1.6 | 1.5, 1.8, 2.4 | 0.7, 1.1, 1.1 |
| Longest pause in a reply, s: two, four, six | 0.45, 0.59, 0.71 | 0.60, 1.05, 1.91 | 0.33, 0.62, 0.76 | 0.69, 0.78, 1.02 |
| New conversation of 114,000 tokens | 38.9 s | 19.3 s | 39.3 s | 19.1 s |
| Calls right | 278 of 278 | 544 of 544 | 353 of 353 | 447 of 447 |

- In the morning Qwen was 59, 86 (three agents) and 96% ahead on the usual tasks. On tasks from another repository it is further ahead than on the usual ones, which DeepSeek's start file knows in part; for everyday work those are the more honest figures.
- Tokens a second as they ran don't compare models or loads: a few replies of thousands of tokens raise them (six of 95 with four agents on the usual tasks). Loads before these cut replies at 1,000 tokens.
- DeepSeek's stages compute 50 to 53 and 48 to 50% of the time with four and six agents and wait for the CPU 15 to 25 and 13 to 22%.

## Settings and builds held against each other in the night of 24 December

Thresholds were written down before each run (the referee's sheet of the count "Opus against Astra"). Labs compare on one load or against loads that agree within 0.6%; served loads of one profile differ by up to 4%.
Two traps: the first run behind a load is 1 to 2% slower, so off/on/on/off needs a run ahead that doesn't count; and another rounding writes other texts with other drafts, so such arms are held against each other at equal rows a window (`equal_rows.py`).

| What | Lab or run | Result | |
|---|---|---|---|
| `FNX_DS41_ADAPT_LEAD=5`: an expert moves in only when it is clearly hotter (served: 1) | `placement8.sh`, own2, against two own2 loads | a window -0.86 ms (-4.0%) on the mean of four kinds of text, shorter in all eight cases; moves 9.4 to 4.3 a window, cold experts +13% | passed |
| `FNX_DS41_BULK_CPU_US=141,65,22.5,1024`: the short reads' prices up to 1,024 rows (served: 512) | `short_reads.sh`, twelve sizes, four repeats | reads of 540 to 1,024 tokens -10.3% (84 ms), 512 and 1,100 unchanged; another rounding: in the read gate 3 other first choices in 2,144 tokens, 19 after experts have moved | passed |
| `FNX_DS41_BULK_BESIDE=32` | same | -1.5% on 48 to 240 tokens (wanted 4) | not passed |
| A read that is through keeps its turn (#65) | six agents, seven minutes an arm | no read gives way any more (21 of 298 before), but 19 in 20 first words within 6.5 s instead of 5.4; turns +1% | not passed |
| 304 columns a job in the CPU pool; both threads of its cores | `cpu_pool_bench` | -0.1 to -0.5% (wanted 3); -3.4% on a 512-row call (wanted 5), small calls up to +2.5% | not passed |
| `FNX_CPU_POOL_MIX=2`, not served so far | same | a 512-row call -9%; decoding and real reads to be measured | open |
| Short questions get in first behind long reads (`FNX_READS_IN_ORDER=1`) | served: two writers, six long reads, 114 short turns | 19 in 20 first words within 2.5 s instead of 5.8; a long read 6% longer a token | passed |
| A finished reader joins at once, its first row riding along in the writers' next window (A1, third form, #85) | served, 120 joins | first word 51 ms sooner, the writers' longest gap unchanged; the two forms before made it 21 ms longer | passed |
| A waiting request wakes the engine (A9, #86) | served, 24 turns a side at the same twelve moments | 19 in 20 first words 0.32 s sooner (-0.84 to +0.05) | passed, not very firm |
| `FNX_DS41_BULK_UNPACK=1`: a read's matrices unpacked while the cards wait for the CPU | `short_reads.sh` | reads of 96 to 540 tokens 7.3 ms shorter, same bits | passed |
| `FNX_DS41_BULK_CPU_US=0,80,10,8192`: prices fitted to what a copy costs | same load | 540 to 1,100 tokens -8.6%; 118,000 tokens in 44.0 to 44.4 s; another rounding: 18 other first choices where moved experts give 19 | short reads passed, the long one not |
| `FNX_DS41_BULK_ROWS=768`: a smaller room for the bulk read, more experts | `placement8.sh` | a window -1.7%, but with 5% fewer rows in it: nothing at equal rows, tokens a second -2% | not passed |
| The draft's head and chain over four cards (#77) | its own lab, off/on/on/off | a draft pass for two streams -1.11 ms, a window -1.26 ms, the same drafts | passed |
| Results before the draft's seed (#72) | the same | +0.02 ms against the last run without it; the first run behind a load is 1 ms slower whatever is set | not proven |
| `FNX_DS41_ANSWER_SUM`, `ASK_NARROW`, `ONE_FENCE` (the CPU's requests and answers) | the kernels' hold, 93 runs on one load | -0.44, -0.28, -0.14 ms a window | passed |
| `FNX_DS41_POOL_NEAR`, `SHARED_FIRST`, `STORE=520`, `ANSWER_HALVES`, `SUM_PARTS` | the same | -0.11 (wanted 0.12), slower, nothing in two groups, -0.06, -0.06 | not passed |
| Routed experts' h inside the kernel (`FNX_DS41_H_INSIDE`, A21, #82) | kernel test; `vary_reads.sh` | 0.25 ms a check; whole windows -0.21 ms, the same tokens | passed |
| `FNX_DS41_ADAPT_PAUSE=4,1`: experts a read asked for move in while the other stage reads | `placement8.sh`, on top of `ADAPT_LEAD=5` | another 0.56 ms less a window, short reads +0.1% | passed |
| `FNX_DS41_BULK_RAWS=6`: six copy buffers (#73) | served, against its reference | 111,553 tokens in 40.3 s instead of 43.6, the same words | passed |
| `FNX_DS41_SHORT_JOBS=1` (C4, #83), `FNX_DS41_TILE_BY_KEY=1` (C1, #76) on real reads | `vary_reads.sh` | C4: reads of 96 to 512 tokens -3.9%; C1: the long read -1.2%, the shortest 3 to 5% slower; the same answers | passed |
| `FNX_DS41_BULK_FETCH=16`: long reads fetch experts ahead | its own lab, 20,345 tokens | -10.5%, of which the six buffers bring 9 | not passed |
| The read hand-over (`FNX_DS41_READ_LINE=2`, #75), six agents | on and off in turn, 12 minutes | 19 in 20 first words within 4.2 s instead of 5.9, turns +4%; but writers' pauses up to 1.30 s (limit 1.0) | not passed; second form to come |
| A lookup behind the drafter's words (`FNX_BLOCK_LOOKUP=8`, #74) | its own lab | answers -0.4% time a token over whole runs, -9% while both streams write; agents' turns nothing | not passed |
| `FNX_DS41_WARM=1` or `0` for 3 (A16), `FNX_DS41_HINT=0` | `decode_arms.sh`, forward half | +0.18, +0.70, +0.03 ms a window | not passed |
| The draft planner's row prices of today's kernels | its own lab | nothing by the time streams are occupied, -3.7% by whole runs with six | not passed |
| All that had passed by 09:10 with the same bits, together on one build | `vary_reads.sh` | the same tokens, a window 1.3 to 2.8 ms (5 to 9%) shorter | sound |

## The night's winners, served together

24 December 2026, one build with everything on switches (all-2-602e70d0), the kernels' package and own2 under every load, `agent_bench.py --turns 20 --secs 150 --even`, two and six agents. Each figure against both loads with nothing on (`1224-092440-arm8-one-none`, `1224-124620-arm8-one-none2`); by the
engine's windows (`window_rate.py --arms`) / by the agents' turns, 150 tokens written and 350 read (`turns_equal.py`).

| | Nothing on, 1 and 2 | A: moves, requests, reads, drafts | B: kernels, queue, front end | **Both** |
|---|---|---|---|---|
| Two agents, turns an hour | 2,559, 2,531 / 2,276, 2,299 | +8% (4 to 12) / +15% (9 to 22) | +4% (0 to 7) / +4% (-3 to 14) | **+14% (9 to 19) / +23% (16 to 31)** |
| Six agents | 3,630, 3,569 / 2,715, 2,662 | +5% (2 to 8) / +10% (4 to 14) | +9% (6 to 12) / +11% (6 to 19) | **+12% (9 to 15) / +14% (8 to 20)** |
| 19 in 20 first words within, two / six | 2.0 / 5.7 s | 1.7 / 5.0 | 2.2 / 5.2 | 1.9 / **4.7** |
| New conversation of 114,000 tokens | 43.2 s | 38.2 | 42.5 | 38.6 |
| Loads | 2 | 2 | 2 | 2 (`1224-120918`, `1224-135009`) |

- **A:** `FNX_DS41_ADAPT_LEAD=5 FNX_DS41_ADAPT_PAUSE=4,1 FNX_DS41_BULK_UNPACK=1 FNX_READS_IN_ORDER=1 FNX_DS41_DRAFT_CARDS=1 FNX_DS41_ANSWER_SUM=1 FNX_DS41_ASK_NARROW=1 FNX_DS41_ONE_FENCE=1 FNX_DS41_BULK_RAWS=6 FNX_DS41_BULK_CPU_US=0,80,10,8192`
- **B:** `FNX_DS41_GRID_CARRY=1 FNX_DS41_QUERY_ONCE=1 FNX_KEPT_TEXTS=12 FNX_DONE_EARLY=1 FNX_JOIN_AT_ONCE=500 FNX_GIVEWAY_WAKE=1 FNX_DS41_H_INSIDE=1 FNX_DS41_TILE_BY_KEY=1 FNX_DS41_SHORT_JOBS=1 FNX_DS41_BULK_CPU_US=141,65,22.5,1024`; both together with B's prices.
- Two loads with nothing on lie 1 to 2% apart, by both ways of counting. No load has a loss by the limits written down before: turns, first words, longest wait, answers. All 1,450 complete tool calls were right.
- A shortens the window and long reads, which two agents feel; B works where requests stand in line, which six agents feel. Together they add up.
- With six agents the CPU pool is busy 51% of the time and the stages wait for it 18 and 16%: that is where more would have to come from.
- The prices of reads change the rounding; before they serve for good they go through a second read gate with moved experts.

**Four agents,** both together (`1224-135009-arm8-one-both2`), beside the kernels' package of the morning with the old start file (`1224-043604-room8`): 143 tokens a second in all, reads and waits included (118); an agent writes at 68 a second (median); a new conversation of 114,000 tokens is read in 38.5 s, a turn's read of
100 to 511 tokens in 0.33 s, of 512 to 4,095 in 1.32; the first word comes after 1.2 s (19 in 20 within 3.7, the longest 4.8), a turn takes 3.1 s. Turns an hour at equal work +22% by windows (18 to 26), +24% by turns.

## Where a stream's time goes

One agent alone gets 83 tokens a second with every read and pause in it, 124 while it writes; with four agents a stream gets 35, with six 23 (`stream_bill.py`; one agent `1224-143630-arm8-solo`, the others `1224-135009`, same settings). A turn, with ranges by drawing the turns anew:

| | Four agents: s | of the time | tokens/s lost | Six agents: s | of the time | tokens/s lost |
|---|---|---|---|---|---|---|
| windows take longer because others write too | 1.24 | **27%** (24 to 31) | 23 | 1.50 | 26% (23 to 30) | 22 |
| waits before its own read | 0.78 | **17%** (13 to 22) | 14 | 1.48 | 26% (22 to 30) | 22 |
| stands still while others are read | 0.56 | **12%** (10 to 15) | 10 | 0.79 | 14% (11 to 17) | 11 |
| its own read, its first word | 0.58 | 13% | | 0.55 | 10% | |
| writes, as if alone | 1.10 | 24% | | 0.86 | 15% | |
| the client's pause, the rest | 0.25 | 6% | 0 | 0.50 | 9% | 5 |
| **a turn** | **4.52** | | **47 of 83** | **5.68** | | **60 of 83** |

A window takes 24.3 ms alone and 13.3 ms more for each other stream that writes at the same time (12.3 to 14.5); while others are read, a writer stands still for 0.51 s of each second. What the 13.3 ms are made of (`window_bill.py`, from the engine's own accounts every five seconds): 2.7 the cards' own rows, 2.6 waiting for the CPU's experts,
0.4 the draft; the remaining 7.7 a window waits for the other group's window to leave the stage. That last part is a difference between two accounts, not measured by itself.

## Reads handed over from stage to stage (#75)

A read begins on the first stage as soon as the one before has left it (`FNX_DS41_READ_LINE=2`), and whoever writes stands still for 150 ms at most before a window gets in between. On and off every 40 s within one run (`FNX_DS41_READ_LINE_IN_TURN=40`), all-3-8615b020, profile 256 without the night's winners; judged by the prefill
agent's `verdict_line.py`, whose limits were written down before any run.

| | Four agents, 907 s (`1224-153140-arm8-line-four2`) | Six agents, 489 s (`1224-151450-arm8-line-six2`) |
|---|---|---|
| Turns an hour at equal work | **+6.5%** (0.3 to 12.7), +2% asked for | +2.3% (-7 to +10), +4% asked for: **missed** |
| Longest pause inside a reply, off and on | 0.65, 0.80 s (1.0 allowed) | 0.78, 0.90 s |
| 19 in 20 first words within | 3.4 to 2.5 s (-28%, -41 to -17) | 4.3 to 3.0 s (-31%, -45 to -3) |
| A stream waits before its own read, a turn | 0.74 to 0.36 s | 1.04 to 0.55 s |
| Tokens/s a stream, waits in it | 24.7 to 26.3 (+6%, -8 to +27) | 17.6 to 18.9 (+8%, -11 to +30) |

- `window_rate.py`, which leaves five seconds out behind each switch, says +5% (0 to 11) and +6% (0 to 11). One such run is exact to 3 to 4%.
- With six agents the pool of 983,040 positions ran short in the last 31 s, and seven conversations were parked, all while it was on. A second run ends before that; both are to be judged together.
- The first form failed in the morning on a pause of 1.30 s. In the lab the second gives the same bits and first words as one read after another.
- It can't run together with `FNX_DS41_ADAPT_PAUSE`, which moves experts in the pauses it does away with.

## The first served profile, from its own file

`serve/sfnx-ds41-8card.json` as it stands in the tree (`profile_agents.sh`: nothing of this bench's settings gets in; the running engine's own process had its 63 settings), one load, 24 December 21:06 (`1224-205026-profile8`). 349 of 349 requests ended, 325 of 325 calls right, the longest pause inside a reply 0.64 s, the page store never short.

| | Two agents | Four | Six |
|---|---:|---:|---:|
| Turns an hour with equal turns (150 written, 350 read) | 2,473 (2,355 to 2,679) | 2,852 (2,702 to 3,043) | 3,169 (2,997 to 3,343) |
| Qwen Flash-Next at its best, the same day | 3,410 (+38%) | 4,654 (+63%) | 4,937 (+56%) |
| By the engine's windows, against the plain engine | +9% (4 to 12) | - | +8% (6 to 11) |
| By the engine's windows, against all winners of the night | not told apart | -5% (-8 to -1) | not told apart |
| Tokens a second a stream, its waits included | 59 | 32 | 22 |
| First word, s: half within, 19 in 20 within, longest | 0.55, 1.8, 2.3 | 0.92, 3.6, 6.6 | 1.55, 4.7, 10.3 |

A new conversation of 114,000 tokens takes 39 s. Against the DeepSeek of round two's parent it lacks the hand-over of reads and the kernels that were not in `main` yet.

**Do streams that share this engine get each other's words? No** (`mixed.py` on the same build): not one in 193,055 characters of answers, thinking and tool calls from 124 requests, and 96 of 96 judged answers are the ones the request gets by itself.

## Do sums rounded to fp16 between the cards cost the answers anything, over a whole context?

A bulk read rounds them at every hop (`FNX_DS41_BULK_SUM32` unset), and every result here was made that way. `read_gate.sh` had fp32 sums as a control for a turn's last read; this is the whole context (`whole_context.sh`, one load, the first profile's settings, `1224-210610-whole-context`): two conversations that agents had with the model, read from the first token to
180,000, three times each. Behind 108 reads come 11,207 tokens of the model's own replies. **Cleared, by the rule written down before the run.**

| fp16, as it is served, against | What the replies' tokens cost more | Another first choice |
|---|---:|---:|
| fp32 sums | +0.0005 +- 0.0005 nat (0.0010 allowed) | 11.3 in 1,000 (14.2 allowed) |
| the same in chunks of 2,048 rows, a change that does no harm | -0.0001 +- 0.0005 | 11.2 in 1,000 |

One conversation by itself is at +0.0014 +- 0.0006, the other at -0.0004 +- 0.0008; the rule counts both together. What fp32 costs in reading time: +10 and +11% for 121,000 and 128,000 tokens at once (40.0 to 44.1 s), +4.9% for turns of 100 to 1,000 tokens, +8.1% for longer ones, +1.6% under 100.

## A service comes to its container's memory limit

Two hours and forty minutes of somebody else's agents on one load (`1224-172334-serve8`, 1,649 requests, none lost by the server): after 34 minutes the engine stood still for 3 seconds with two streams writing and nobody reading. The container had come to its limit of 228 GB. The engine has 160 GiB of its own; what filled the rest are the pages of the two Engram
files, which are mapped (161 GB; a row of 210 bytes brings a page of 4,096). From then on the kernel made room inside the engine's own page faults: 40,833 times at the limit, 19.9 s in which everybody waited. A load reads the model through the same memory and always comes to the limit, but by the time it serves there is room again, so runs of 20 minutes do not show it. What a
service should have instead: no limit that counts file pages, and a guard on the engine's own memory.

**An hour of four agents with those settings, on the build meant for daily use** (`hour.sh`, `1224-213325-hour`: `main` 1d993151 with the served profile, its own front end with the clock per request; container 250 GB, 176 GiB for a process): 2,103 of 2,104 requests, no pause inside a reply over 1.0 s (longest 0.86), no stop, no word of any clock, nobody waited
for memory, 1,891 of 1,891 calls right; 2,701, 2,748, 3,082 and 2,042 turns an hour by quarters, the last with the read lengths of real agents. The rule written before it says "not good" all the same, for two things of the test's own: its client let a conversation grow past 262,144 tokens, which the server refused, and it had not thought of the store of parked
conversations, 2.82 of the 2.88 GiB by which the engine's memory grew. That store stops at its budget: in the run above it was full after 75 minutes, at 6.1 GiB, and stayed there for two hours. The box's memory was completely full only for the last 11 minutes. A second run, with the client repaired and real read lengths throughout, is prepared.

## The Q2 file, more than six agents, and Qwen's form for service

The night to 2026-12-26, one load an arm, the standard agent benchmark; turns an hour of all agents together if every turn wrote 150 tokens and read 350 (`turns_equal.py`).

| | Two agents | Four | Six | A new conversation |
|---|---|---|---|---|
| The second served profile (#109), MXFP4 (`1225-122656-profile8-2`) | 2,838 | 3,257 | 3,469 | 114,000 tokens in 37.9 s |
| The Q2 port on that profile's build (b3d8db75: its kernels unchanged and 40 more), MXFP4 (`1225-225634-q2-mx-agents`) | 2,903 | 3,404 | 3,594 | 37.7 s |
| **The same build, UD-Q2_K_XL** (`1225-234703-q2-agents`) | **3,077** | **4,042** | **4,586** | 35.3 s |
| Qwen Flash-Next, its settings of 24 December once more (`1226-001250-qwen8-anchor`) | 3,697 | 4,796 | 5,039 | 116,000 tokens in 19.2 s |
| Qwen, the form meant for service (`1226-045100-qwen8-service2`) | 4,518 | 6,189 | 6,299 | 16.5 s |

The smaller file brings 6, 19 and 28%: more of its experts fit on the cards, and the more agents write at once, the more of them a window asks for.

**Beyond six agents there is hardly more work done** (`profile_more.sh`, `1226-041956-q2-more`, the Q2 file with ten lanes, one load): 4,832 turns an hour with six (4,705 to 5,016), 5,080 with eight (4,883 to 5,309), 4,916 with ten (4,813 to
5,053). A stream gets 35, 25 and 22 tokens a second, 19 in 20 first words come within 1.8, 2.6 and 2.9 s, no pause was longer than 1.00 s. All 657 requests were answered; with ten the room for K/V was 84% full.

**The hour of four agents on Qwen's form for service** (`qwen_hour.sh`, `1226-050108-qwen-hour`): 2,586 of 2,586 requests and 2,570 turns, where DeepSeek's second profile made 1,628. Seventeen whole conversations of 115,000 tokens began beside three
writers and had their first word after 26 to 32 s (59 to 177 s with DeepSeek). The writers stand still meanwhile: 116 replies have a pause over 1.0 s, the longest 5.8 s; with DeepSeek none has, the longest is 0.63 s.

## Do the CPUs sleep between two jobs?

No (2026-12-24, four agents at work, three times ten seconds, `idle_states.py`). The pool's cores are awake 97 to 100% of the time; they go into C6, out of which a core comes after 133 us, 1 to 8 times a second and then stay there for
milliseconds: real pauses, not the gaps between two jobs. The uncore clock stands at 2.8 GHz, its most. The engine's other threads are not tied to a CPU: those that serve the cards run mostly on CPUs 54 to 70, the second threads of the
pool's cores on node 1, whichever node their card is on.

## Thinking and answers apart

In every run above a window brings 2.3 to 2.7 tokens while the model thinks and 4.7 to 5.3 while it answers (`draft_windows.sh`): the profiles change when a window runs, not what is guessed. While thinking 1.8 to 2.2 drafts are offered and 1.3 to 1.7
kept; in answers 4.1 to 4.7 and 3.7 to 4.3, and in 78 to 87% of those windows every draft offered was kept, so more than five might pay there.

## Somebody else's agents: the run in omnigent

23:50 to 00:42 UTC, sharing from 256 tokens, 983,040 positions, #52's front end (`first_hour8.sh serve`; `serve_report.py` from a record without any text). **223 requests, all completed, no error in either log.** Two sessions worked at once 92% of
the time, never more; contexts grew to 53,000 tokens.

| | Requests | First word: half within | 19 in 20 within | The longest | Written (median) | Tokens a second while writing (median) |
|---|---|---|---|---|---|---|
| read under 256 tokens | 81 | 0.3 s | 0.5 s | 3.1 s | 467 | 71 |
| 256 to 3,999 | 138 | 1.7 s | 3.7 s | 4.6 s | 235 | 67 |
| 4,000 and more | 4 | 5.8 s | 15.1 s | 15.1 s | 557 | 89 |

Both together wrote 109 tokens a second while somebody was served. With two at once the stages computed 56 and 55% of the time, waited for the CPU 7 and 6%, drafted 0 and 21%, waited for each other 13 and 12% and stood idle 24 and 7%: more
computing than in the agents' benchmark at 133,000 tokens (54 and 51%), with less to wait for from the CPU. 2.8 million of the 3.0 million prompt tokens were known from the turns before.
