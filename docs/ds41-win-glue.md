# DeepSeek: two waits of the host between windows (`FNX_DS41_WIN_GLUE=1`)

On eight cards with two writers or more the last stage sets the pace: in 9 of 10 windows it starts 3 to 5 ms after the first stage's rows are there. What lies between two of its windows
is therefore, by that trace, time that every word pays for. Most of it is the drafter. The rest is the host, which twice waits for the cards only to send the next thing. This setting takes both waits
out. Off by default, read as a `BatchDecoder` is made. **It has not run on the cards yet.** What it may be worth, and how little that rests on, is below; the card check is in `tools/win-glue-card`.

| | Today | With it |
|---|---|---|
| The 64 best of every row, from which a word is drawn | the host waits for the window, sends their kernel to four cards and waits again | the cards make them right behind the window, and the host waits once |
| The other group's window on the last stage | is queued once this group's draft is back | is queued right behind this group's draft |

It needs `FNX_BATCH_DRAFTS=block`, `FNX_DS41_DRAFT_CARDS=1` and `FNX_DS41_NEXT_FIRST=1`, and is refused without them. The first part helps from one writer on, the second from two groups on
(`FNX_DS41_SERVER_PIPE=1`). Greedy windows have no such words: only the second part does something there.

## What it may be worth

**An estimate at best.** It comes from the trace of 27 December 2026 (eight V100s, Q2, two writers, 67 windows between two others), and that trace passed none of its own gates. An independent review of it found that it does
not establish a gain that can be had: much of what looks like late launches is the host waiting for a draft whose words it needs. On the first stage that is some 2 ms of every "late" gap, and nothing here touches it. What the
trace does carry is the order of things on the last stage and, for its gap alone, the times: the engine's own events, without the tracer, give the same median (3.88 and 3.90 ms against 3.91).

| From one window's end to the next one's start on the last stage, us | |
|---|---:|
| the host reads the window and books it, then sends for the best words | 637 |
| their kernel | 86 |
| read back, words drawn, commit, the draft sent | 282 |
| the draft | 2,880 |
| the host reads the draft and queues the next window (187 to the last of the four cards) | 168 |

The way there and back for the best words is 289 us, of which 93 are the kernel and its copies. The wait for the draft would become the three copies, the fetch and the graph's start, some 25 us. If all of the rest went, a window
would take 0.20 + 0.16 = **0.36 ms less at the very most** on the mean (0.30 on the median), of 13.0 ms with two writers and 16.3 with four. Six were not traced. Whether any of it arrives is for the card check to say.

The fetch kernel of a window (5 us, `FNX_DS41_FETCH=1` has one for all), the start of its graph (some 35 us) and the look at the first stage's flags (6 us where the rows are there) are too small to go after.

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
- **The stage's lock is handed over.** The draft has held it (`bulk_gate`) since before its first launch, and the window's part is launched under the same hold; then it is let go. So nobody waits for it in between, and a piece of a
  bulk read that wants the stage meanwhile comes behind both on every card. No card can wait for another one that has them the other way round. Today the draft holds the lock until it is back, so a read's thread now gets it some
  2 ms earlier.
- **The hand-off between the stages stays as it is**: the same flags, numbers, release and acquire (`src/pipe.cuh`), the same limit of 20 s. A window that is queued earlier does not start earlier than its card is free, and its
  patience begins as it starts.
- **The draft's results** are copied before the window begins, into memory that only the next draft writes.

### When something fails

- **One limit, from the draft's launch on.** The 30 s that the host gives a draft count from the moment it is queued, and the next window's launch is within them. The host asks for the time as it comes back from that launch, and
  while it is still there, a watch looks at the clock
  (`SubmitWatch`): an expert that never arrives, or a launch that the driver takes no more of, holds the host itself, and nobody would look at the draft. Then the watch ends the process, by the way that a prompt's read ends it when
  it stands still (`Engine::stuck`): it says why, waits for nothing and unwinds nothing.
- **A launch that fails half way**, on some of the four cards: the Engine is lost at once and says "the next window could not be queued behind the draft", with the reason. Nothing more is taken from it, and the server ends.
- **A card that does not come to the draft:** its own kernels give up after about 10 s, the host after 30, and the Engine is lost as before. What is new is that the other group's window may be queued behind that draft. It runs to
  its end, since each wait in it has a limit of its own, or never starts, like all that is behind a card which stands still. Nobody reads it: `finish` asks `fault_check` first.
- A window with an error word: `finish` throws before `top_tokens` can be asked. Best words with a NaN or an infinity among the logits: refused as before, by the slot's own error word.
- A drain (somebody joins, a read wants the cards, a reply is stopped) settles the windows on their way as ever. Best words that were asked for come with their window, whoever queues its last part.

`bin/ds41_session_test` has a launch that never comes back with a read waiting behind it, and one that fails with two of four cards done. In the real engine neither has been provoked (below, "Open").

## The draft's price

The planner adds what the last draft took to the price of a window (`Engine::last_draft_ms`, by the host's clock) and chooses by it how many drafts the next one gets. The next window's launches are no part of that. Where the host
comes back from them before the draft is over, it sees the end as it happens. Where it comes later, the cards say when that was: how long after the last draft whose end the host did see (`EndClock`, two timed events). What was
worked out this way is never measured from, and never more is taken off than the launches took. A second after the last sight a draft is waited for as without the setting, and is a new one.

## What is the same, and what may differ

- **At a fixed plan** (`FNX_BATCH_FIXED`), with experts held still: the same bits, so the same words at the same seed.
- **With the planner as it is served, no promise of that kind can be made, with this setting or without it.** The plan hangs on the clock today: `last_draft_ms` is in it, whatever the row prices are. At a point where one draft more or
  less is a close call, two runs of the same build can check another number of drafts. At a temperature above 0 other draws are then used for other words. **As long as the model's probabilities for each next word are the same**, their distribution stays: the number is chosen before the window's
  draws, and each draft stands or falls by the model's own probability for it. How many rows a window has does not change those probabilities (its bits are the same at any width, `docs/ds41-window.md`); experts that move can. `bin/ds41_session_test` shows both with the setting off: with a draft at 0 or at 400 ms, 2,117 of 24,000 replies differ at the same seed, and the words come equally
  often (chi-square 226.7 at 240 degrees of freedom).
- **Experts that move** follow the picks of all rows that were checked, rejected ones too, and so the plan. Where an expert is computed, on a card or by the CPU, decides the last bits of a sum, and with them the probabilities
  themselves, by rounding. So with experts that move, as they are served, the two distributions are not exactly the same one, only the same to rounding. That holds between any two runs of today's build as well.

## Open before anybody may serve with it

The gain is not proven and small at best, so it is measured first (the check's first slot). Only if that passes are these done, and **until both are done nobody may serve with this setting**:

1. **A healthy expert's copy that takes longer than the draft's limit ends the engine.** Where threads copy the experts (without `FNX_DS41_PIN=1`; with it, as in the served profile, the cards order the copies and the host does not wait), the next
   window's part waits on the host for an expert that is due (`Residency::wait`). Behind a draft that wait is within the 30 s. To do: where a due expert's copy would hold the host up, leave the early launch out and queue the window as
   without the setting.
2. **The check's fault slot does not prove enough.** To do: count the parts that were really launched, have a piece of a bulk read waiting when the fault comes, and mark the fault in the stream of words, so that any word behind it is
   refused for a launch that fails and for one that stands still. The slot does not run until then.
