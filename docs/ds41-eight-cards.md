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

Turns an hour at equal work, by all the engine did in the phase (`window_rate.py --arms`):

Two agents, a turn of 89 windows and 439 new tokens

| | Stretches of 5 s | Windows a second | Tokens read a second | Turns an hour at equal work (95%) | Against the first | First word: 19 in 20 within, the longest |
|---|---|---|---|---|---|---|
| plain | 30 | 26.7 | 149 | 1114 (1055 to 1151) | - | 2.6, 3.1 s |
| quick | 39 | 26.6 | 190 | 1210 (1171 to 1237) | +9% (+4 to +15) | 2.9, 4.2 s |
| 256 | 38 | 32.7 | 140 | 1279 (1255 to 1300) | +15% (+11 to +22) | 2.0, 2.6 s |
| 1024 | 32 | 28.9 | 199 | 1271 (1225 to 1303) | +14% (+9 to +21) | 2.2, 2.9 s |

Windows a second in stretches with about as much read, and at the mix all arms have together

| | 0 to 40 tokens a second | 40 to 110 tokens a second | 110 to 200 tokens a second | 200 to 330 tokens a second | 330 and more | at the common mix |
|---|---|---|---|---|---|---|
| plain | 37.3 (7) | 29.5 (5) | 25.4 (9) | 19.6 (7) | 13.7 (2) | 25.4 |
| quick | 44.3 (3) | 35.6 (5) | 29.2 (12) | 22.3 (13) | 14.3 (6) | 29.4 |
| 256 | 41.9 (12) | 37.4 (7) | 30.6 (6) | 24.0 (9) | 19.5 (4) | 30.7 |
| 1024 | 40.8 (8) | 35.9 (4) | 31.3 (5) | 23.1 (6) | 17.8 (9) | 29.9 |

Three agents, a turn of 89 windows and 291 new tokens

| | Stretches of 5 s | Windows a second | Tokens read a second | Turns an hour at equal work (95%) | Against the first | First word: 19 in 20 within, the longest |
|---|---|---|---|---|---|---|
| plain | 51 | 33.1 | 146 | 1443 (1406 to 1472) | - | 2.6, 3.3 s |
| quick | 39 | 35.7 | 134 | 1497 (1452 to 1535) | +4% (+0 to +8) | 2.0, 4.3 s |
| 256 | 49 | 37.0 | 112 | 1484 (1453 to 1514) | +3% (-0 to +6) | 2.6, 3.5 s |
| 1024 | 41 | 37.2 | 120 | 1504 (1441 to 1569) | +4% (-1 to +10) | 2.1, 4.0 s |

Windows a second in stretches with about as much read, and at the mix all arms have together

| | 0 to 40 tokens a second | 40 to 110 tokens a second | 110 to 200 tokens a second | 200 to 330 tokens a second | 330 and more | at the common mix |
|---|---|---|---|---|---|---|
| plain | 45.8 (12) | 41.0 (10) | 30.5 (12) | 22.2 (13) | 17.9 (4) | 34.6 |
| quick | 48.1 (7) | 39.4 (9) | 33.6 (16) | 23.5 (5) | 22.8 (2) | 36.3 |
| 256 | 43.7 (16) | 39.4 (11) | 31.9 (10) | 30.1 (12) | - | 36.7 |
| 1024 | 48.1 (16) | 41.7 (7) | 29.7 (8) | 25.8 (5) | 19.1 (5) | 36.0 |

By each turn's own first word and windows (`agent_arms.py`) it looks different, -6% for quick with two agents, +7 and +11% for the sharing arms with three: that way does not count what the others' reads cost a stream, and the arms' agents
drew very different amounts to read (104 to 190 tokens a second). `agent_bench.py --even` ends that for later runs. Every arm is one load.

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

- **The faster host work alone brings most of the gain,** +9% (+4 to +15) with two agents and +4% (0 to +8) with three. The bottleneck study had predicted +7 and +3% before the arm ran, by replaying plain's turns.
- **For ordinary work sharing adds a little with two agents and nothing with three:** against quick, 256 makes 6% more turns with two (+3 to +10) and 1% fewer with three (-4 to +2); 1,024 does the same, 5% and 0%. The two can't be told
  apart with one load each.
- **What sharing changes is who waits.** When a new conversation of 133,000 tokens arrives, the two at work wait up to 48 s (plain) or 61 s (quick) for a first word, and 4 s with sharing; its own first word comes after 126 s instead
  of 47. The work done is the same: the two finish 26 turns in those 126 s; without sharing one in the first 47 s and, at their usual rate, 25 in the rest. Alone, a long read is as fast in every arm.
- **That nobody stands still is the give-way rule's doing, not the sharing's.** The sharing arms also have the newer rule (`giveway_new_tokens`: a long read lets shorter ones past). Quick with that rule alone, on a load of its own: the others wait
  5 s at most, and the newcomer 168 s. Sharing on top of it brings the newcomer's wait down to 126 s and gets about a tenth more work done meanwhile (windows, short reads and the long one put together).

The replay also puts another cut between the stages within 1% of 20 + 20, so none was tried: that holds until the draft is moved or gets faster.

## Does more load fill the cards? Two to six agents

Sharing from 256 tokens throughout. Two and three agents are the arm above (786,432 positions); four, five and six worked at once for 130 seconds each on another load with 983,040 positions, all with 133,000 tokens and more.

| | Stretches of 5 s | Windows a second | Tokens read a second | Turns an hour at equal work (95%) | Against the first | First word: 19 in 20 within, the longest | One agent's turn, s |
|---|---|---|---|---|---|---|---|
| two | 38 | 32.7 | 140 | 1637 (1608 to 1662) | - | 2.0, 2.6 s | 4.4 |
| three | 49 | 37.0 | 112 | 1737 (1685 to 1781) | +6% (+3 to +10) | 2.6, 3.5 s | 6.2 |
| four | 21 | 28.6 | 281 | 1754 (1507 to 1920) | +7% (-8 to +18) | 4.2, 7.0 s | 8.2 |
| five | 21 | 29.8 | 247 | 1772 (1688 to 1864) | +8% (+3 to +14) | 4.1, 6.6 s | 10.2 |
| six | 20 | 29.4 | 298 | 1834 (1626 to 1948) | +12% (-1 to +19) | 6.6, 13.2 s | 11.8 |

| | Compute | Wait-cpu | Draft | Wait-other-stage | Idle | CPU pool |
|---|---|---|---|---|---|---|
| two | 54, 51 | 12, 9 | 0, 17 | 17, 18 | 17, 5 | 37 |
| three | 52, 49 | 16, 11 | 0, 16 | 19, 21 | 14, 4 | 44 |
| four | 49, 46 | 16, 16 | 0, 10 | 26, 25 | 8, 3 | 46 |
| five | 49, 46 | 16, 15 | 0, 10 | 26, 25 | 9, 3 | 48 |
| six | 47, 44 | 17, 18 | 0, 9 | 29, 27 | 7, 3 | 49 |

**More load hardly fills the cards.** Three agents get 6% more done in all than two, six 12% (-1 to +19), and every further one mostly makes the others wait: one agent's turn grows from 4.4 to 11.8 s, the longest wait for a first
word from 2.6 to 13.2 s. The stages even compute a little less, and nvidia-smi sees the cards in use 70 to 73% of the time with four to six agents, 77 to 80% with two and three.

**The reads stand in line.** Somebody's prompt is being read 54 to 63% of the time with four to six agents, 22 to 25% with two and three. A read of under 256 tokens takes 0.3 s, but waits 0.2 s before it with two agents, 1.2 with
four and 3.0 with six. A short read keeps one stage busy at a time, so the stages wait for each other more the more agents there are. What would help is the next read beginning in the first stage while the last one is in the second:
of the 1.0 s that a request waits before its own read with four agents, 0.7 s go by while somebody else's is read (six: 1.3 of 2.6 s). Reading all waiting prompts in one pass would save only 13 to 18% of the reading time: 64% of the reads find
nobody else waiting with four agents, 41% with six.

**Medium reads starve with six agents.** A read gives way to every shorter one that waits, however often (`giveway_new_tokens`, `giveway_times: 100`). With six agents 10 of 86 reads had done so; they had some 1,300 tokens to read, waited 7.5 s on the
mean and 13.2 s at the longest, and all four of the slowest one in twenty were such reads. The longest let nine others past, among them reads of 1,233 and 644 tokens. The rule is there for long reads, and those still need it; it should
only let clearly shorter ones past, or end after a few seconds. (The server reports such a read as one new token and the rest as cached.)

**Room:** with 983,040 positions nobody was refused, parked or paused for want of pages, not even with six agents. That costs 25 experts on the cards (4,335 and 3,928).

Four to six had about twice as much to read a second as two and three (247 to 298 tokens against 112 and 140), and ran on another load. The table puts them at equal work, but over that distance the ranges are wide. (An earlier
form of this table had no gain at all from four agents on: it took the reads that had given way for one token each, as the server reports them.)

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
