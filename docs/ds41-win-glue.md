# DeepSeek: two waits of the host between windows (`FNX_DS41_WIN_GLUE=1`)

On eight cards with two writers or more the last stage sets the pace: in 9 of 10 windows it starts 3 to 5 ms after the first stage's rows are there. What lies between two of its windows
is therefore time that every word pays for. Most of it is the drafter. The rest is the host, which twice waits for the cards only to send the next thing. This setting takes both waits
out. Off by default, read as a `BatchDecoder` is made. **It has not run on the cards yet.** The forecast and its basis are below, the card check is `serve/ds41/win_glue.py`.

| | Today | With it |
|---|---|---|
| The 64 best of every row, from which a word is drawn | the host waits for the window, sends their kernel to four cards and waits again | the cards make them right behind the window, and the host waits once |
| The other group's window on the last stage | is queued once this group's draft is back | is queued as soon as this group's draft is queued |

It needs `FNX_BATCH_DRAFTS=block`, `FNX_DS41_DRAFT_CARDS=1` and `FNX_DS41_NEXT_FIRST=1`, and is refused without them. The first part helps from one writer on, the second from two groups on
(`FNX_DS41_SERVER_PIPE=1`). Greedy windows have no such words: only the second part does something there.

## What it is worth

From the trace of 27 December 2026 (eight V100s, Q2, two writers, 67 windows between two others, us). The trace made this gap less than 1% longer: the engine's own events say 3.93 and 3.91 ms
without it.

| From one window's end to the next one's start on the last stage | 4,053 |
|---|---:|
| the host reads the window and books it, then sends for the best words | 637 |
| their kernel | 86 |
| read back, words drawn, commit, the draft sent | 282 |
| the draft | 2,880 |
| the host reads the draft and queues the next window (187 to the last of the four cards) | 168 |

The way there and back for the best words is 289 us, of which 93 are the kernel and its copies: **0.20 ms less**. The wait for the draft becomes the three copies, the fetch and the graph's start,
some 25 us: **0.16 ms less**. Together 0.36 ms of 13.0 ms a window with two writers and of 16.3 with four: a forecast of 2.8 and 2.2%, not a measurement.

What was not worth it: the fetch kernel of a window (5 us, `FNX_DS41_FETCH=1` has one for all), the start of its graph (35 us, behind the draft it is hidden anyway) and the look at the first
stage's flags (6 us where the rows are there). On the first stage nothing of this kind counts with two writers or more: it waits for its group's words.

## Why the results are the same

**A stream runs what it gets in the order in which it gets it, and that order does not change.** On each card of the last stage it is, with the setting and without: window, its best words, the
commit's work, draft, next window. All of it goes through the one stream `CardBuf::st` (the drafter's first card uses it too: `FNX_DS41_DRAFT_CARDS=1` insists on that). What changes is how much of it
is there when the card comes to it. `bin/ds41_session_test` runs the real decoder and the real scheduler of the parts (`PipeSched`) with it on and off over 400 random cases with one to six
lanes, compares both stages' streams entry by entry, and every word and draw.

### The best words behind the window

- **The question is known at the launch.** It is the window's rows and each row's penalties: the lane's last words and the rows before it. A lane's text stands still while its window is on its way.
  The same function makes them at the launch and when they are asked for, and `top_tokens` compares both. Another question ends in an error, since the penalties are in the logits by then.
- **What goes up** (penalties, a zero for the error word) goes with the window's own small arrays, before its graph. It comes from page-locked memory of the window's slot, which is not written
  again before that window is committed. The arrays on the card are one set for all slots: the window before has used them earlier in the same stream.
- **The kernel** stands behind the graph. The graph's own pick of the best (`argmax`) has read the logits before the penalties change them.
- **What comes back** goes into the slot's page-locked memory, before the event `ev1`. `finish` has always waited for that event on every card before it reads anything, and a finished event makes
  the copies before it visible to the host. So no word can be read early, and none of an older window: `StageWin::top` is the window's, and is gone with it at the commit.

### The next window behind the draft

- **Nothing in it depends on the draft.** It is the other group's, launched on the first stage long ago. The rows that this draft offers go into a later window.
- **All of the draft is queued on all four cards first**, then the lock of the stage (`bulk_gate`) is let go, then the window's part takes that lock itself. So every card has the draft before the
  window, and a piece of a bulk read, which takes the same lock, comes before or behind either as a whole. No card can wait for another one that has them the other way round. Today the draft holds
  the lock until it is back, so a read's thread may now queue some 3 ms earlier; it could always end up before or behind the window.
- **The hand-off between the stages stays as it is**: the same flags, numbers, release and acquire (`src/pipe.cuh`), the same limit of 20 s. A window that is queued earlier does not start earlier than
  its card is free, and its patience begins as it starts.
- **The draft's results** are copied before the window begins, into memory that only the next draft writes. The host waits for the event behind those copies, 30 s at the most, as before.

### When something fails

- A card that does not come to the draft: its own kernels give up after about 10 s, the host after 30, `Engine::draft_block` marks the Engine as lost, and nothing more is taken from it. By then the
  other group's window may be queued behind the draft, which is new. It runs to its end, since each wait in it has a limit of its own, or never starts, like all that is behind a card which stands
  still. Nobody reads it: `finish` asks `fault_check` first.
- A launch of the next window that fails while the draft is out: the same end, by the same way.
- A window with an error word: `finish` throws before `top_tokens` can be asked. Best words with a NaN or an infinity among the logits: refused as before, by the slot's own error word.
- A drain (somebody joins, a read wants the cards, a reply is stopped) settles the windows on their way as ever. Best words that were asked for come with their window, whoever queues its last part.
- The end of an Engine waits for every stream first, as before.

## What may differ

Which drafts a window takes, by the planner's clock, as with any setting that changes how long something takes (`docs/ds41-speed.md`). With experts that move, which ones do. Neither changes a
word at temperature 0 with experts held still.
