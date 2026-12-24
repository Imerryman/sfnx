# DeepSeek V4.1 Flash: the card time of a decode window

`FNX_DS41_WINDOW_FAST=1` turns on eight settings that take time off the cards in every decode window. The results are the same bits. Off by default, read once as an Engine is made and kept
by it. Over the served profile it also needs `FNX_DS41_RING=3`, since `serve/sfnx-ds41.json` says 1 itself. It needs `FNX_DS41_DENSE_FAST`, `_ATTN_FAST`, `_ATTN_MMA` and `_SUM_FIRST=1`, the CPU pool, stages of two or four cards, and about 115 MB more on each card.

Eight V100s (20 + 20 layers, the drafter on the second stage's first card), 192 tokens a stream, temperature 0, experts that stay where they are, 2026-12-24. One run each; today's settings as each
text's second run, since its first reads Engram rows from the disk:

| ms a window, tok/s | Rows a window | Today | With it |
|---|---|---|---|
| a story | 1.4 | 37.3, 34.8 | 35.3, 36.7 |
| Rust | 3.9 | 32.1, 110.8 | 28.6, 124.6 |
| two writers of code | 6.9 | 45.2, 141.6 | 40.2, 161.9 |
| the same two in two groups (another load) | 4.1 | 21.0, 163.2 | 19.1, 179.1 |
| three writers | 9.7 | 55.4, 167.8 | 49.1, 189.1 |

Six V100s, two loads, 2026-12-23:

| ms a window, tok/s | Rows a window | Today | With it |
|---|---|---|---|
| a story | 1.4 | 46.7, 29.2 | 44.4 to 45.0, 30.3 to 30.7 |
| Rust | 4.2 | 45.3, 83.0 to 83.2 | 42.4 to 43.2, 87.1 to 88.7 |
| two writers of code | 7.5 | 68.5 to 68.6, 101.8 to 101.9 | 64.7 to 64.9, 107.6 to 108.0 |
| the same two in two groups | 4.1 | 35.5, 104.9 to 105.2 | 33.6 to 33.7, 110.5 to 110.8 |
| three writers | 10.5 | 75.1 to 75.4, 129.6 to 130.0 | 70.2 to 70.5, 138.4 to 139.0 |
| a prompt of 128,000 tokens | 2.8 | 50.5, 50.1 | 45.6, 55.4 |

Eight cards gain more, since the cards are what a window waits for there. On six the CPU ends nearly every layer of the first stage, and only what a layer does before its request for the CPU
counts: the first stage's cards compute 17 to 23% less, and a window is 4 to 10% shorter.

## The eight

Each has a switch of its own, to try it alone or to take it back out. The times are what each took off a window on eight cards, alone or with what it needs, one run each: story, Rust, two
writers. Two runs of the same are up to 0.2 ms apart.

| Setting | What it does | ms | Memory a card |
|---|---|---|---|
| `FNX_DS41_RING=3` | the sums between a stage's cards with two values a word and no tag | 0.0, 0.3, 1.3 | |
| `FNX_DS41_MERGE` | the ten small kernels between a layer's projections in five launches | 0.9, 1.0, 1.1 | |
| `FNX_DS41_ENGRAM_SHARE` | each card makes its part of the two Engram projections, beside the experts of an earlier layer | 0.5, 0.2, 0.2 | 4.3 MB |
| `FNX_DS41_ROUTER16` | the routers' weights are all BF16 values and are read as such; a file where they are not is refused | 0.2, 0.1, 0.3 | 3.9 MB a layer |
| `FNX_DS41_SMALL_CODE` | the boundary and the router in less code | 0.8, 0.8, 1.1 | |
| `FNX_DS41_SHARE` | the cards share the hyper-connections and the router, in windows of up to 2 rows on four cards and 8 on two; needs `_RING=3`, `_MERGE`, `_ROUTER16` | 1.4, 1.7, 2.4 with the three it needs | 2.4 MB |
| `FNX_DS41_SCORE_SHARE` | the cards share the indexer's scores and picks where a query sees more than 4,096 compressed rows; needs `_MERGE` | 1.0, 1.1, 1.4 with `_MERGE`; 2.4 more at 128,000 tokens (six cards) | 3.1 MB |
| `FNX_DS41_SUM_HALVES` | a warp adds its partial sums up by halves | 0.3, 0.9, 1.7 | |

**An engine takes only sets that have run together**, and refuses the others at its start: none; each one alone on top of what it needs; `_RING=3` with `_MERGE` and `_ROUTER16`; all eight; all but
one with what stands on it. A misspelt name of one of them is refused too. `FNX_DS41_WINDOW_FAST=2` turns nothing on and takes any set that can work. It is for a lab; the server refuses it.

**When a card does not answer.** After about 10 s (at full clock) the window fails, with every window behind it; after up to 20 s if the card comes after the others have given up, as it may then
wait once itself. Nothing more comes out of that Engine: no tokens, scores or drafts, no commit and no further window. Then the server ends. Once a card has flagged an error, whatever it was,

- it asks the CPU for nothing more. The CPU may still be at a request that the card has given up on, in a slot that a later window would write again;
- nobody on it waits any longer for another card's word, or for the CPU.

The waits before that all have an end: 2 s for an answer of the CPU, 20 s for the rows of the stage before, 1.4 s at a barrier, 11.6 s at the shared boundary's, whose blocks may be waiting for a
late card. Who waited in vain at a barrier reads nothing of the row. Each leaves its error with the card, and the host reads every card's before it takes anything. A value between the cards that is
not finite does the same: the bits are promised for finite numbers. All of this holds without the eight settings, too.

**Why no word is lost.** These words carry no tag. The card that reads one clears it, and its writer may write there again only once that clear is done. So between a clear and the next write
there is always a whole launch in which every card releases to every other and acquires from it. Which one, for every kind of word: `src/ds41_words.cuh`. No test can show that (a lost word is
a matter of luck). `tools/ds41_words_ptx.py` looks that the compiler made one whole 64-bit operation of every word, and that every hand-over has its own release and its own acquire.

## Six more, on top of the eight

Off unless set, each by its own switch, and only with all eight. The same bits, too.

Eight V100s, one load on 2026-12-24, 192 tokens a stream, temperature 0. A range is two runs, everything else one:

| ms a window, tok/s | Rows a window | The eight | And the six |
|---|---|---|---|
| a story | 1.4 | 35.0 to 35.1, 37.0 | 34.5, 37.6 |
| Rust | 3.9 | 28.5 to 28.6, 124.3 to 124.8 | 27.5, 129.3 |
| two writers of code | 6.9 | 39.8 to 39.9, 160.3 to 160.8 | 38.7, 165.5 |

With the drafter's `FNX_DS41_DRAFT_AHEAD` (#66) on as well, three writers take 41.9 ms a window and not 48.9, 222 tokens a second and not 190.

What each of them gives was measured one by one in a lab's build, one run each (story, Rust, two writers; 0.2 ms are noise). An engine takes the six only all together.

| Setting | What it does | Less |
|---|---|---|
| `FNX_DS41_WITNESS_APART` | the word that a launch releases and acquires, so that no other word is lost, in a block of its own beside the data and not before it; needs `_RING=3` | a sum 3.1 to 3.4 us less: 11.6 to 8.5 at one row; a window 0.1, 0.3, 0.4 ms |
| `FNX_DS41_SHARE_ONE` | one program for a layer's two shared boundaries: what they have in common is in the SM already when the second one comes; needs `_SHARE` | a window of one row 0.35 ms, wider ones nothing |
| `FNX_DS41_SHARED_PLANES` | the shared expert over split rows, a step's loads before its sums; needs `_SUM_HALVES` | 26 to 18 us at four rows, 18 to 15 at one; a window 0.1, 0.5, 0.5 ms |
| `FNX_DS41_LOADS_FIRST` | the projections the same way; needs `_SUM_HALVES` | windows of four rows 0.9 ms, others nothing (29 to 17 us for a layer's first projections at four) |
| `FNX_DS41_WEIGHTS_ONCE` | weights are loaded as what nobody reads twice, so that the L2 gives them up first and keeps the kernels' code; needs the two above, `_ROUTER16` and `_SMALL_CODE` | a window 0.3, 0.2, 0.1 ms |
| `FNX_DS41_LEAN_ATTENTION` | the attention's tiles in less code, its inputs all at once; needs `_MERGE` | a window 0.0, 0.2, 0.3 ms |

## Kernels in another shape

From a review by Astra 6.3 (2026-12-24), each with the bits of the kernel it stands in for and a setting of its own: `src/ds41_tries.hpp`. **All are off by default.** A server gets
them only as they have been served, all together and nothing left out: `_GRID_CARRY`, `_QUERY_ONCE`, `_SHORT_JOBS`, `_TILE_BY_KEY=2048`, `_H_INSIDE` and `_BULK_UNPACK`, over `_WINDOW_FAST=1` with the six above,
`_ASK_NARROW` and `_ONE_FENCE`, in chunks of 4,096 rows and 2,048 beside a writer, prompts from 32 rows on in bulk (`_BULK_LEAST=32`). Others are for a lab (`FNX_DS41_WINDOW_FAST=2`). A setting that would do nothing, since what it stands on is off, is refused with the reason, for a lab too. That is asked in one place, of what the Engine really has
(`src/ds41_sets.hpp`), and a line at the start says what is on. They are the process's, not an Engine's: a second Engine beside the first with other ones, or another attention, is refused before it has set anything. A lab's
arm that changes a loaded Engine's bulk settings is asked the same questions.

**What "the same bits" rests on.** For the grids: a calculation on the host, for every number that can be a group's largest and for drawn rows. For the scores, the tiles, the expert jobs and `_H_INSIDE`: the same as the parent's
kernel, byte for byte; there is no other reference. All of it for finite numbers. What an infinity gives is as undefined as in the parent's kernel (a NaN made an integer).

**What is there with all of them off:** their settings are read and checked; the attention's launches go through wrappers that ask for them; a bulk read's launch copies its list of jobs and counts them by size; the kernel of the tiles by key is
registered in every process, and with eager loading, which a server has, all of the new kernels' code lies on the cards. A launch takes the kernel that it always took, with the same machine code (but for `k_norms`, whose
registers nvcc deals out otherwise as soon as there is more beside it).

The kernels alone, on V100s on 2026-12-24, every byte the same; us over all launches of a check through the 40 layers, behind 96 KB of other code and 14 MB of other reads:

| Setting | What it does | 4 / 8 / 12 rows |
|---|---|---|
| `FNX_DS41_GRID_CARRY` | a scale's exponent from the largest value's bits by one addition, for a division and `ilogbf`; index queries go straight from their codes to int8 | 1,126 / 1,562 / 2,002 to 886 / 1,212 / 1,536 |
| `FNX_DS41_QUERY_ONCE` | an index query is turned, rounded and packed by one launch, not again by every block of 256 keys; needs `_MERGE` | the scores alone, behind the one above: 368 / 577 / 786 to 227 / 357 / 478 |
| both | | 1,126 / 1,561 / 2,002 to 742 / 991 / 1,224 |
| `FNX_DS41_TILE_BY_KEY` | a bulk read's attention: its tile of keys is filled by lanes that lie key by key. Today eight neighbours store into one of shared memory's eight groups of banks. `=ROWS`, 512 to 8192: in chunks of so many rows and more, never in shorter ones | 512 rows with picks: 817 to 723 us a launch |

In the engine, on eight cards on 2026-12-24, off / on / on / off on one load:

- **Whole windows, the first two together:** 0.11 to 0.94 ms less a window in six sets of one to three writers, 0.5 on the mean, with the same tokens. (The last pass with both off is missing: the run's time was up.)
- **Reads, the last one in every chunk, however short:** 118,000 tokens in chunks of 4,096 rows take 1.2% less. Short reads gain nothing up to 1,100 rows, and the shortest lose: 10 ms at 48 rows, 6 at 96, 2 at 128. So the
  setting takes 512 rows at the least. Between 1,100 and 4,096 rows nothing has been measured; 2048 is what has been served.

`bin/ds41_tries_attn_test` compares every byte with today's kernels (`check`) and times both by turns (`time`); one card, no model.

## Gate, up and h in one launch

`FNX_DS41_H_INSIDE=1` takes a launch out of every layer's routed experts. A block sums 32 rows of gate and the 32 of up that go with them, and makes h's 32 values of them in its shared
memory (`src/ds41_guh.cuh`). The same bits. It needs `_SUM_HALVES`, and a server takes it only in the set named above. A layer's routed experts on one V100, slices of 832 columns, with
`_SUM_HALVES` and `_WEIGHTS_ONCE`, 2026-12-24:

| Rows of a window | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Three launches, us | 78.0 | 114.1 | 146.0 | 172.4 | 229.9 | 292.4 | 401.8 | 521.0 |
| Two launches, us | 73.5 | 113.2 | 145.4 | 167.6 | 222.1 | 289.0 | 389.5 | 503.6 |
| Less, us | 4.5 | 1.0 | 0.6 | 4.7 | 7.8 | 3.4 | 12.3 | 17.3 |
| Less on a slice of 320 columns, us | -1.6 | 0.4 | 0.4 | -4.1 | -3.4 | -4.2 | 7.9 | 5.5 |

A layer that waits for the CPU gains nothing by it.

Two settings are about jobs of one row, which most of a window's are: at four rows, 17.6 experts have the 24 picks. Off by default, the same bits:

- **`FNX_DS41_LIVE_SUMS=1`** (needs `_H_INSIDE`; windows of three rows and more): that kernel adds up the rows that a job has, not the window's four or eight.
- **`FNX_DS41_DOWN_REGS=1`** (needs `FNX_DS41_MX_SPLIT=1` and `_SUM_HALVES`; windows of four rows and more, slices of 544 to 1,024 columns): in the down product a lone row's h goes straight
  into the registers of the lanes that need it, not through shared memory.

## What it has been held to

- **Whole windows of 1 to 16 rows** against today's settings, on six cards and on eight: a story, Rust, two and three writers of code, two windows on their way, 128,000 tokens alone and beside a
  short text, a temperature of 0.6, the ring's tags running out, no graphs, a prompt in windows of 32 rows, one read in bulk beside a stream. 104 runs, 129 streams: each wrote what its prompt was
  answered with first, but for two. Those are the same stream with experts that move, once with today's settings and once with the eight: from its 44th token on it writes something else, in both alike.
  (Experts move by a window's rejected rows as well. One of the moved ones was compared with the file in each of these runs; `window.sh` takes 40 since.)
- **The scores of 680 tokens** in windows of 1 to 16 rows: the 64 best of every place, bit for bit, with all eight, all but one (six cards) and each alone (eight).
- **The six** with all eight, on eight cards: 10 runs, 15 streams, the same text; the scores of those 680 tokens, the same bits. Not yet: experts that move, a read beside a stream, a card that comes late in a
  whole window (the kernels' tests have it).
- **The kernels' own tests** compare every byte against the kernels they stand for: the sums, the merged kernels, the shared boundaries and picks, the router and the experts, at up to 16 rows
  and more. Lanes of different lengths in one window: three for the merged kernels, sixteen between 3 and 262,100 rows for the picks. 24,000 requests on each stage, taken by a host thread the
  moment their number shows: all whole.
- **Failures:** a card that begins a window 12 s after the others, one that never comes, a barrier that runs out, a value that is not finite.

`serve/ds41/window.sh` does all of it, the kernels' tests first (3 minutes). `PARTS=sets`, 22 minutes: today's settings, all of them and all but one, each of these arms with the scores of a text in
windows of 1 to 16 rows, held to today's bit for bit. `PARTS=alone`, 19 minutes: one setting at a time, a prompt read in windows of 32 rows, experts that move, a read beside a stream, every
kernel's times, and a card that comes 12 s late. It ends with 0 only if every test passed (and says how much it compared) and every run came with the settings, tokens, scores, groups of streams and
window sizes it was asked for, moved experts and ran windows beside the read where it had to, and recorded no graph: they are there before the first request.

## Why less code is faster

An SM keeps about 125 KB of code. In a loop of kernels that fits, all of it stays; above that all of it is fetched again, 0.13 us a KB from the L2 and 0.38 from memory
(`bin/ds41_code_test`). A layer of a window runs through some 210 KB at one row and 340 at six, so a kernel's length counts even where nothing of it is slow. What is written out for speed in one
place is paid for in the next.

## Tried and left out

- A request for the CPU behind the fence of its last store alone: 5 to 9 us less for a request, within the noise in windows, and it was not shown that the host sees what the other blocks
  wrote.
- Picks without a sort: 26 to 16 us for a list of 2,100 rows, but no window got shorter by more than the noise, and it is 120 lines.
- The experts' down products with a row over four lanes, for narrow slices: 7 to 18% less for a layer's experts at one row, 0.3 ms a window, near the noise; 90 lines.
- All three parts of a layer's experts in one launch: 2.4 times as long.
- Blocks moved so that short kernels do not all start on the same SMs: no effect.
- From the same review, built and measured on 2026-12-24, us a check at 4 / 8 / 12 rows: a boundary's 80 parts of z^2 side by side for its read (5 more / 54 / 43 less of 1,571 to 2,255); the experts'
  activations in shared memory spread over all eight groups of banks (70 / 23 / 0 less of 3,113 to 6,120); a sum that looks for its three words before it waits for the first (39 / 38 / 32 less of 2,044 to
  5,413); the attention's tiles by key in a window (15 and 12 more, 23 less). The argument was right each time, the loads and stores did what it said, and the time went elsewhere.
- Two matrix rows a warp for the narrow projections at 9 to 12 rows: 13 to 20% longer.
- Attention's last projection sending its results straight to the cards that add them up (the same review's B9, branch `ds41/astra-send-early-20261224`), so that the sum need not read and send them: the
  same bits, but projection and sum together took 77 us and not 44 at four rows, 235 and not 70 at eight. A lane there has 8 bytes for one place on another card, and they go over PCIe by themselves; the sum's
  32 lanes have 256 bytes side by side.
- The offset of the experts' 4-bit products worked out once at the quantisation (its B7), on paper: for a job of one row, 57 to 70% of a window's, it saves 16 instructions a step and costs 16.
