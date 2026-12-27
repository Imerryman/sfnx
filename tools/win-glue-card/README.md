# The card checks of `FNX_DS41_WIN_GLUE`

One slot of eight cards, under ten minutes, with the owner's OK. A second one, for launches that fail, is **closed** until the open conditions in `docs/ds41-win-glue.md` are done; both have to pass before anybody serves with
the setting. The rules below were written before any run.

## First slot: words, bits and times (one load)

| Part | What runs | What it shows |
|---|---|---|
| The same words | four and six writers at temperature 1 with fixed seeds and a **fixed plan** (`FNX_BATCH_FIXED=5`), 160 words each, two of them with penalties: off, on, off again | every word alike. Off against off says whether the comparison means anything |
| The same bits | four such writers with the switch on. Before the penalties go into a row's logits they are copied, and the old way is run over the copy | each row's 64 best scores and words, to the bit. Only rows whose best words really came with their window count |
| The time | 2, 4 and 6 writers and 4 beside two prompts of 300 and 1,100 tokens, at the fixed plan. Off and on by turns, five pairs each, the order turned round from pair to pair | ms a word, from the last writer's 8th word to the first writer's last |
| As it is served | 4 writers with the planner's own choice, off and on by turns | that nothing gets slower. **Not** that words are the same: the plan hangs on the clock with the switch off as well |

The words of the timed parts are given: replies that the model once wrote for an agent, put in place of the drawn ones after all of the sampler's work (`given_replies.hpp`, as in the bench). Experts stay where they are.

**A timed pass counts only if it is whole**: every writer has come back with exactly the words of the file and ended by its length; both reads with exactly their three words, ended by their length, begun once all wrote and over before
the first writer was; all times finite and above zero. What is missing is not made up for: one such pass, and there is no PASS.

Changes are the mean of the pairs' log ratios of on against off. An interval is 95%, by Student's t over the pairs.

- **PASS** needs all of these:
  - the same words, and at least **200 rows** with the same bits, **100 of them with penalties**, and none that nobody compared; no window of the decoder sent for its best words the old way;
  - with **4 and with 6 writers** each at least **1.0% less** time a word, and an interval that lies below zero;
  - with 2 writers and with 4 beside the reads at most 0.5% more, as it is served at most 1.0% more;
  - the two reads together at most 5% longer;
  - **a clean end**: the engine's own exit code is 0 after `QUIT`, the container ends by itself, docker says that it is gone, and the host's watchdog has ended and says that it had nothing to do.
- **FAIL**: other words, or one of the limits missed.
- **INCONCLUSIVE**: off differs from off, too few rows compared, a pass that is not whole, fewer than four pairs of a class, times without the switch that scatter by more than 1.5% (3% as it is served), or a gain within the scatter.

The most that the trace leaves room for is some 2% with four writers, and it does not prove that (`docs/ds41-win-glue.md`). A run that misses 1.0% is a real answer: the setting goes.

## Second slot: a launch behind a draft that fails (two loads). Closed

It does not run yet: it does not count the parts that were really launched, does not hold a read's piece waiting as the fault comes, and does not mark the fault in the stream of words. What is there so far:

Four writers and a prompt of 1,100 tokens that is read beside them. The twentieth window that is queued behind a draft while the prompt is read does not get onto the last stage's third card (`LABFAULT`, in `Engine::stage_part` itself):

- **throw**: that card's launch is refused, while the others may have theirs. The engine has to say so and end with code 1 within 15 s, with no word behind it.
- **stall**: it never comes back. The engine has to end by the draft's own limit of 30 s: between 20 and 45 s after its last word, with the reason, by code 1.

## What they do not show

Experts that move (they are held), six agents with their own reads, long conversations. That is a served run's, after both.

## Files

- `card.py`: the driver and the rules. What it says is a candidate; the host's script makes a PASS of it once all has ended. `rehearse.py`: both without cards, with eleven runs of which eight are broken in some way.
- `lab.patch`: what the lab's engine has over this branch: given words, `LABSET`, `LABHOLD`, `LABGIVE`, `LABTOP`, `LABFAULT`, a line for every window, and the comparison. A served engine has none of it.
- `.github/workflows/ds41-win-glue.yml` rehearses, builds and keeps the kit.
- `q2-files.json`: the served model's files and their sizes: **six** parts of a file whose name counts seven (the seventh is an Engram table, which comes from another file), the two Engram files and the drafter. Before the
  engine starts each has to be there with its size, and no other part beside them.
- `card.py preflight` does all of that, and looks at the container and the program's libraries, with no card and without starting a model.
- A run leaves `identity.json` beside its result: the settings as the engine had them, the hashes of the profile, the words and the engine, and each model file by its size and the hash of its first and last 4 MiB.
