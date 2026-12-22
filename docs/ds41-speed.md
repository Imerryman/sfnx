# DeepSeek V4.1 Flash: speed settings

Everything here is off by default. Measured on the box's six V100s (stage 0: 2x32 GB + 2x16 GB on NUMA node 0, layers 0-26; stage 1:
2x16 GB on node 1, layers 27-39), UD-Q4_K_XL, 34 CPU threads, DSpark drafts of five, 4,096 tokens of context for six lanes.

| Through the server, two loads each, in the order old, new, new, old | Old stack | New settings | Maya v1.2.35 |
|---|---|---|---|
| **12 held-out prompts, one client**, tok/s | 26.4 (16-38) | 49.2 and 49.1 (27-79) |  |
| **15 graded coding cases, one client**, tok/s | 49.2 and 49.6 (44-54) | 100.9 and 100.6 (94-107) | 71.2 |
| first reply, median | 1.45 s and 1.41 s | 0.92 s and 0.93 s | 1.45 s |
| 6 long answers, one client, tok/s | 38.9 | 80.6 |  |
| 6 long answers, three clients at a time, all together | 44.0 / 44.3 | 85.1 / 82.8 |  |
| 6 long answers, six clients | 51.1 | 91.0 |  |
| 6 graded cases at once, all together, four bursts | 44.5 / 47.6 / 44.8 / 48.6 | 75.2 / 80.2 / 76.0 / 81.2 | 39.5 / 47.0 |

One stream's rate is from its first token to its last; "all together" counts every token from the first request to the last token, prompts
included. The expert placement is the shipped one in every arm. The graded cases are five tasks three times over; the new settings give 102,
98 and 103 tok/s by pass, so the repeats do not carry them. Maya's figures are the archived run of the same 27 requests on the same six
cards. The older record of the old stack is 52.98 tok/s. Both its loads here had 11 to 12% of one socket's experts on the other, and each read
the first pass's Engram rows from the disk: 46 tok/s, then 50 and 51.

All 27 graded answers of either stack pass their checks. Of the 18 extended ones 15
pass on either: ttl-cache reaches its 1,024-token limit before its code is complete, in every arm.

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
| `FNX_DS41_SUM_FIRST=1` | 0.5 to 1.0 | rounding differs |
| `FNX_DS41_DENSE_FAST=1` | not measured alone; 47 us a layer less on stage 0 and 75 on stage 1 at six rows | the same |

What is left is the CPU: 210 cold experts a window at 0.158 ms each, 33 of the 45 ms the model takes for code and more for prose. An expert
is 18.8 MB and the pool reads 127 GB/s, near what eight channels give, so a cold expert costs its read whatever the kernel does. Only
fewer of them, or reading them while the cards work, makes a window shorter.

`FNX_DS41_ADAPT=1` aims at the first and is not there yet: copying the experts that left VRAM back to RAM cost more than it saved, 58.9, 59.9
and 58.9 ms a window against 49.5, 54.8 and 55.0. Leave it off.

## What the settings do

- **`FNX_DS41_RING=1`**: a stage's ring sums without a system fence for every 8-byte word. The same bits. `2` lets every card write to every
  peer; it is slower from two rows on.
- **`FNX_DS41_ATTN_FAST=1`**: the one key-value row a token shares between 64 heads is decoded once for eight of them, and the indexer's
  scores are integer dot products. Sums are taken in another order, so logits move by rounding. How much: about as far as the old kernels'
  own logits move when some experts change places between card and CPU (KL over 64 tokens 5e-4 against 6e-4, 1.7e-3 against 0.8e-3, 2.1e-3
  against 3.3e-3 on three texts), and no further from the CPU reference than they were (2.7e-4 both; 1.2e-3 against 1.1e-3). Greedy answers
  part where two tokens are nearly level: `import` and `from` as a program's first word, 0.4 apart, swap with the placement alone.
- **`FNX_DS41_DENSE_FAST=1`**: the projections whose inputs are ready together share a launch. The same bits.
- **`FNX_DS41_MX_SPLIT=1`**: the experts in VRAM as two planes, codes and scales: 1.5 times the speed at 5-6 rows, 1.8 at 16. The same bits.
  Needs the full CPU pool and `FNX_TIER_ADMIT=0`.
- **`FNX_DS41_DRAFT_FAST=1`**: DSpark's pass uses its whole card when no window is in flight: 9.5 to 4.6 ms.
- **`FNX_DS41_SUM_FIRST=1`**: the cards sum their own experts while the CPU still computes; then each adds the CPU's part.
- **`FNX_DS41_WARM=K`** (0 to 8; 3 is best here): while the cards compute a layer's attention, RAM is idle; the K cold experts the next
  request will likely ask for are read into the CPUs' L3 then. A wrong guess costs nothing else.
- **`FNX_DS41_HINT=1|2`** (with `_WARM`): the guesses come from the next layer's router, run over this layer's rows on the stage's first card
  while it waits for the CPU; 2 rescales the rows by the two layers' norms. Not measured on the cards yet.
- **`FNX_DS41_COMPACT=1`**: window buffers are counted instead of reserved for 4,096-row prompts, and the room goes to experts: 5,304 in VRAM
  on six cards, not 4,624. `FNX_DS41_HEADROOM_MIB` (1,024) stays free on every card. A server needs it: each layout of lanes and row counts it
  meets gets a graph of 4.2 MiB a card, up to 136 of them. With 640 one ran out of memory after 163 captures; now that is refused at the load.
- **`FNX_DS41_ENGRAM_AHEAD=1`**: every Engram row of a window is asked for before any is read. New text cost 7-9 ms a window to launch, now 1-2.5.
- **`FNX_DS41_ARENA_BIND=1`**: the CPU's experts stay on their own socket. Preferred only, 3 to 12% of one half went to the other while the
  page cache was full.
- **`FNX_DS41_LOAD_THREADS=24`**: a load takes 210-245 s, not 430-570.
- **`FNX_PAR_LAUNCH=1`**: the cards of a stage are launched at once: 0.6 ms a window at most.

## Reading prompts

The CPU sets the pace here too: 32 rows ask for about 30 cold experts a layer. The old stack read 94-99 rows a second, the new settings read
154 (`FNX_DS41_COMPACT` and `_RING` give most of that).

Why Maya's rate more than doubles on a long prompt (106 rows a second at 2,048 ids, 240 at 13,584): it hands the CPU 0.1% of the experts there and
streams them to the cards in large batches, by its own log. Its lead on the graded cases was partly the same kind: its cache followed the
five tasks, 62 tok/s on the first pass and 80 and 81 on the next two, while the CPU's share of its experts fell from 21% to 14%.
