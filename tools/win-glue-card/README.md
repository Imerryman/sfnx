# The card check of `FNX_DS41_WIN_GLUE`

What it asks of eight cards, in one load of under ten minutes: does the switch leave every word as it is, and does it save the time that the trace promised? (`docs/ds41-win-glue.md`: 0.36 ms a
window, 2 to 3% of a word's time.)

| Part | What runs | What it shows |
|---|---|---|
| The same words | four and six writers at temperature 1 with fixed seeds, 160 words each: off, on, off again | every word alike. Off against off says whether the comparison means anything |
| The same bits | four writers with the switch on. After each window the 64 best words of its rows are asked for a second time, the old way | each row's scores and words, to the bit |
| The time | 2, 4 and 6 writers and 4 beside two prompts of 300 and 1,100 tokens. Off and on by turns, five pairs each, the order turned round from pair to pair | ms a word, from the last writer's 8th word to the first writer's last |

The words in the third part are given: replies that the model once wrote for an agent, put in place of the drawn ones after all of the sampler's work (`given_replies.hpp`, as in the bench). So both arms
write the same text. Experts stay where they are after the load, and a window takes every draft it is offered (`FNX_BATCH_FIXED=5`), so that the windows are the same as well.

## The rule, written before any run

Changes are the mean of the pairs' log ratios of on against off. An interval is 95%, by Student's t over the pairs.

- **PASS** needs all of these:
  - the same words, and at least 200 rows with the same bits;
  - with **4 and with 6 writers** each at least **1.0% less** time a word, and an interval that lies below zero;
  - with 2 writers and with 4 beside the reads at most 0.5% more;
  - the two reads together at most 5% longer.
- **FAIL**: other words, or one of the limits missed.
- **INCONCLUSIVE**: off differs from off, fewer than four pairs of a class, times without the switch that scatter by more than 1.5%, or a gain within the scatter.

A row with other bits ends the engine, and with it the run. The limit of 1.0% is half of what is expected with four writers. The gap between two windows on the last stage is printed beside it: 5.0 ms today with
four writers, some 0.36 less with the switch.

## What it does not show

Experts that move (the hold is on), six agents with their own reads, long conversations, a card that fails. The first three are a served run's, after this.

## Files

- `card.py`: the driver and the rule. `rehearse.py`: both without cards.
- `lab.patch`: what the lab's engine has over this branch: given words, `LABSET`, `LABHOLD`, `LABGIVE`, a line for every window, and the second ask. A served engine has none of it.
- `.github/workflows/ds41-win-glue.yml` rehearses, builds and keeps the kit.
