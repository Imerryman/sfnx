# DeepSeek V4.1 Flash: the card time of a decode window

`FNX_DS41_WINDOW_FAST=1` turns on eight settings that take time off the cards in every decode window. The results are the same bits. Off by default, read once as an Engine is made and kept
by it. It needs `FNX_DS41_DENSE_FAST`, `_ATTN_FAST`, `_ATTN_MMA` and `_SUM_FIRST=1`, the CPU pool, stages of two or four cards, and about 115 MB more on each card.

**No engine takes it yet:** the eight have only run together beside three more settings that are gone since. Until a lab has run them alone, `serve/ds41/window.sh` is the way to run them.

Six V100s, one load, 192 tokens a stream, temperature 0, experts that stay where they are (2026-12-23). A range is two or three runs, everything else one:

| ms a window, tok/s | Rows a window | Today | With it |
|---|---|---|---|
| a story | 1.4 | 46.4 to 48.7, 28.0 to 29.3 | 44.0 to 44.8, 30.4 to 30.9 |
| Rust | 4.2 | 45.1 to 46.1, 81.6 to 83.5 | 41.8 to 42.5, 88.5 to 90.1 |
| two writers of code | 7.5 | 68.4 to 69.4, 100.5 to 102.0 | 64.0 to 64.5, 108.3 to 109.1 |
| the same two in two groups | 4.1 | 35.3 to 35.6, 104.6 to 105.5 | 33.3 to 33.7, 110.7 to 112.0 |
| a prompt of 128,000 tokens | 2.8 | 50.5 to 50.6, 49.9 to 50.0 | 45.0, 56.2 |

The first stage's cards compute 19 to 26% less. The window gets shorter by less than that, since on six cards the CPU ends nearly every layer of the first stage: only what a layer does
before its request for the CPU counts there. That part went from 298 to 207 us a layer at one row, and from 447 to 309 at five and more.

## The eight

Each has a switch of its own, to try it alone or to take it back out. The times are what one run each took off the first stage's cards, in ms a window: story, Rust, two writers.

| Setting | What it does | ms | Memory a card |
|---|---|---|---|
| `FNX_DS41_RING=3` | the sums between a stage's cards with two values a word and no tag | 0.1, 0.6, 1.4 | |
| `FNX_DS41_MERGE` | the ten small kernels between a layer's projections in five launches | 1.1, 1.0, 1.0 | |
| `FNX_DS41_ENGRAM_SHARE` | each card makes its part of the two Engram projections, beside the experts of an earlier layer | 0.4, 0.4 | 4.3 MB |
| `FNX_DS41_ROUTER16` | the routers' weights are all BF16 values and are read as such; a file where they are not is refused | 0.05, 0.1, 0.2 | 3.9 MB a layer |
| `FNX_DS41_SMALL_CODE` | the boundary and the router in less code | 0.5, 0.5, 0.5 | |
| `FNX_DS41_SHARE` | the cards share the hyper-connections and the router, in windows of up to 2 rows on four cards and 8 on two; needs `_RING=3`, `_MERGE`, `_ROUTER16` | 0.6, 0.2 | 2.4 MB |
| `FNX_DS41_SCORE_SHARE` | the cards share the indexer's scores and picks where a query sees more than 4,096 compressed rows; needs `_MERGE` | 2.0 at 128,000 tokens | 3.1 MB |
| `FNX_DS41_SUM_HALVES` | a warp adds its partial sums up by halves | 0.1, 0.7, 1.5 | |

**An engine takes only sets that have run together**, and refuses the others at its start: none, each one alone on top of what it needs (but `_SCORE_SHARE`), and `_RING=3` with `_MERGE` and
`_ROUTER16`. A misspelt name of one of them is refused too. `FNX_DS41_WINDOW_FAST=2` turns nothing on and takes any set that can work. It is for a lab; the server refuses it.

**When a card does not answer.** After about 10 s (at full clock) the window fails, with every window behind it; after up to 20 s if the card comes after the others have given up, as it may then wait once itself. Nothing more comes out of that Engine: no tokens, scores or drafts, no commit and
no further window. No request goes to the CPU from a card that lacks a word, and nobody waits for another card's word any longer once a card has flagged an error, whatever it was. The waits that
are left all have an end: 2 s for an answer of the CPU in a layer that every card adds up whole, 20 s for the rows of the stage before, 1.4 s at a barrier, 11.6 s at the shared boundary's, whose blocks may be waiting for a late card. Who waited in vain there reads nothing of the row. Each leaves its error with the card, and
the host reads every card's before it takes anything. Then the server ends. A value between the cards that is not finite does the same: the bits are promised for finite numbers. The error stays
without the eight settings, too.

**Why no word is lost.** These words carry no tag. The card that reads one clears it, and its writer may write there again only once that clear is done. So between a clear and the next write
there is always a whole launch in which every card releases to every other and acquires from it. Which one, for every kind of word: `src/ds41_words.cuh`. No test can show that (a lost word is
a matter of luck). `tools/ds41_words_ptx.py` looks that the compiler made one whole 64-bit operation of every word, and that every hand-over has its own release and its own acquire.

## What it has been held to

- **Whole windows of 1 to 12 rows**, two writers' of 2 to 12: every stream of 60 runs wrote the tokens of the first run of its prompt. The 128 tokens behind a text of 2,048, in windows of 11
  rows: the 64 best scores of every place, bit for bit. Also with the ring's tags running out and without graphs.
- **The kernels' own tests** compare every byte against the kernels they stand for: the sums, the merged kernels, the shared boundaries and picks, the router and the experts, at up to 16 rows
  and more. Lanes of different lengths in one window: three for the merged kernels, sixteen between 3 and 262,100 rows for the picks.
- **Not run yet:** eight cards; experts that move; a prompt read in bulk beside streams; a temperature above 0 (the sampler reads the 64 best scores); a short and a long conversation in one whole
  window; whole windows of 13 to 16 rows. That lab had three more settings on, which are gone since, so the eight alone have not run together either. The words between the cards have new rules since then, too (a release and an acquire before a slot is used again, a deadline for each launch, an error that stays).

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
