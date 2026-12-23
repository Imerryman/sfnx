# DeepSeek V4.1 Flash on eight V100s

What `serve/ds41/first_hour8.sh` showed on 2026-12-23, step by step. Two V100s of 32 GB and two of 16 on each socket, 20 layers on each side (`FNX_STAGES=0-3:0-20,4-7:20-40`), the drafter on card 4,
engine 5c41e89 (#44) compiled for eight cards, 786,432 K/V positions, `vm.compaction_proactiveness=0`. How the figures are made: [ds41-bench.md](ds41-bench.md).

## The cards

The two new 32 GB cards passed the acceptance test: 240 memory patterns over 29.9 GiB without an error, half a minute of matrix products checked against the CPU at 87.2 and 86.6 TFLOPS (an old 32 GB card: 88.1),
13.1 GB/s from the card, 62 C at the peak. All kernel tests of the engine pass on all eight.

The load takes 225 to 230 s. **8,288 of the 15,360 experts stay on the cards (4,351 and 3,937), 54%, against 34% on six.** Least free memory: 396 MiB, on card 0.

## Agents at 133,000 tokens, plain engine

| | Six cards, 27 + 13 layers | Eight cards, 20 + 20 |
|---|---|---|
| Two agents together, tokens a second with their reads | 46 | **86** |
| Three agents together | 55 | **102** |
| First word at the median, two and three agents | 1.2, 1.3 s | 0.64, 0.90 s |
| 100 tokens of a turn, two and three agents | 3.6, 4.1 s | 2.0, 3.0 s |
| 133,000 tokens read | 70 s | 46 to 56 s |

What the stages do, percent of the time (first stage, second stage; a wait inside a sum across the cards counts as computing):

| | Computes | Waits for the CPU | Drafts | Waits for the other stage | Idle |
|---|---|---|---|---|---|
| Two agents | 48, 45 | 12, 9 | 0, 14 | 18, 23 | 22, 10 |
| Three agents | 48, 44 | 15, 11 | 0, 15 | 18, 23 | 19, 7 |
| Six cards, two agents | 38, 17 | 29, 15 | 2, 0 | 19, 54 | 12, 15 |

STEP_C_COMES_HERE
