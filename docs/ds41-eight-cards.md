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
texts differ too, and with them how well they can be drafted; the same texts on both are the labs' business.

What the stages do, percent of the time (first stage, second stage; a wait inside a sum across the cards counts as computing):

| | Computes | Waits for the CPU | Drafts | Waits for the other stage | Idle |
|---|---|---|---|---|---|
| Two agents | 48, 45 | 12, 9 | 0, 14 | 18, 23 | 22, 10 |
| Three agents | 48, 44 | 15, 11 | 0, 15 | 18, 23 | 19, 7 |
| Six cards, two agents | 38, 17 | 29, 15 | 2, 0 | 19, 54 | 12, 15 |

A request is running for each agent nearly all the time (1.95 of 2 on the mean, 2.92 of 3), so what is idle is not the agents' pauses. A stream has one window on its way at a time; two of them over two equal stages keep a
stage busy about two thirds of the time as a rule of thumb, and 60 and 68% were measured (computing, waiting for the CPU's experts, drafting). More than that takes more streams, or windows that begin before the last one's
verdict.

STEP_C_COMES_HERE
