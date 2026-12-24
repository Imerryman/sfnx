# DeepSeek: drafts drawn from DSpark's own distribution

`FNX_DS41_DRAW=1` (off by default). A request with a temperature gets drafts that are drawn from the drafter's distribution, and not its best token at every place. The replies keep the model's distribution
exactly. Greedy requests, and everything with the switch off, run as before.

## Why

DSpark states a chance for every draft. It was trained on 1 - TV(drafter, model), which is the chance that a token *drawn* from the drafter's distribution stands when it is judged by min(1, p / q)
([DSpark paper](https://arxiv.org/html/2607.05147v1), 3.2), and DeepSeek's own code draws (`forward_head` in `inference/model.py`: `sample(logits, temperature)`). This engine offered the best token, which stands with
the model's probability of it, p(d). Where the model itself is undecided that is less: in 469,635 windows of thinking at temperature 1.0 (Polyglot, 2026-12-23) 58% stood of the drafts said to stand with 0.7 to 0.8, in
answers, where the best token has nearly all the probability, 71%.

## What others measured, and why it seemed to disagree

Project Maya has a switch for the same thing (`DS4_DSPARK_SAMPLE`), off by default, and two figures for it that look like a contradiction. They are two different measurements:

| | The older note (a comment in `ds4_model.cu`, also in Strata) | The newer one (`docs/SETTINGS.md`) |
|---|---|---|
| Says | "the same acceptance on Uranus, 31-32% of 5 drafts a round either way" | "72% -> 82% of them kept" |
| Tool | the one for acceptance, `--spec-eval`: every one of the five drafts is verified, no cut by the stated chance | served requests, five short prompts of 384 tokens |
| Which drafts | all five a round, also those that DSpark itself gives little | only those whose product of stated chances is 0.35 or more |
| Counted | kept, out of five a round, places never reached included | kept, out of those offered |
| Temperature | not said in the note | 1 |
| Speed | none given | about 2% from drawing, 2.5% more with a lower cut for the single place |

Both can be true. The first is an average over all places, and over the unlikely ones a best token can do as well as a drawn one or better: where the drafter is unsure but its first choice is right, the model often has
much more probability on it than the drafter does, and a draw misses it. The second looks only where the drafter is fairly sure, and there a draw wins. So the older note says nothing against drawing under a cut, and it
is a warning against drawing without one. `FNX_DRAFT_ODDS` measures both on this engine, place by place.

## The log: `FNX_DRAFT_ODDS=FILE`

A line a window and sampled stream, numbers only: for every drafted place what DSpark said, p of its best token, and the sum of min(p, q), which is how often a drawn one stands; also that sum for sharper and flatter
draws and for draws among a few. With `FNX_BLOCK_CONF=0 FNX_BATCH_FIXED=5` every place of every window is seen. Both ways are compared on the same windows, so some thousand are enough; two runs that each write their own text
would need hours for a few percent. `serve/ds41/draft_odds.py FILE` makes the tables. The log reads what the window has fetched anyway, draws no random number and changes nothing that is written; the draft pass brings
its 64 best logits a place along for it.

RESULTS: open.

## How a draft is drawn

An exponential race (`src/ds41_draw.hpp`): every token gets a time e / w, e from the unit exponential distribution, w = exp(logit / temperature); the first wins, with probability w / sum w. A small kernel
(`src/ds41_draw.cuh`) runs it on the biased logits between the Markov step and the pick, for the lanes that draw, and overwrites those lanes' keys; the next step's bias and chance then follow from the drawn token as
they do from the best one. Each token's number is a function of the lane's key, the place and the token (Philox 4x32, written from its paper), so nothing depends on how the vocabulary is split. The key is taken from the
request's own random generator, one a pass: the same seed gives the same text under the same conditions as before.

Judging a drawn draft takes the drafter's probability of it and of the row's 64 candidates. The rows of the places offered (0.5 MB each) go to page-locked memory on a stream of their own right after the pass, and are read
when the window comes back 20 to 50 ms later; nothing waits for them. A drawn draft carries along where that lies (`Dist::from` in `src/session.hpp`): who judges it asks for a token's probability and needs to know neither
the draft's place nor its row.

## How many are offered

A place is offered while the product of the stated chances up to it is `FNX_BLOCK_REACH` (0.35) or more. The replies keep the model's distribution only if a place is offered *without knowing its own token*, and the
chances of later places know it. So:

- the length stops at the first place under the limit; no later chance is looked at;
- whether a stream takes DSpark's drafts or a lookup's is settled by the first chance, which knows only the text;
- where several streams ask for more than the window's 16 rows, the longest is cut until it fits, as today (`cut_to_window` in `src/batch_plan.hpp`). That keeps the lowest places of all the streams, so what happens to a place hangs on places
  below it and never on one above it in its own stream, which would know its token. It stays true when lanes are cut twice, in one group and then in another.

Two of today's rules would break it and are not used for drawn drafts: comparing the whole block's expectation with a lookup's, and planning with a price table in which a wider window costs no more than a narrower one.
So would sharing the rows by what each stream asks for, or by the likeliest places first where the window is cut again afterwards.

## How it is tested

`bin/drawn_drafts_test` (no cards; the draw, the rules and the decoder are the engine's own code, the model is made up and its chances are known; `--parts` names its parts, which run side by side):

- the random numbers against the published ones, and 200,000 draws from a row of 800 tokens at each of three temperatures, chi-square;
- the rules by full enumeration: for many small models each, with one, two and three streams, the law of what the streams write together is worked out from every possible draw. It is the model's own to 4e-16. The four
  rules above are run beside it and are caught, off by 0.13 to 0.25 at most;
- 5 million tokens out of the real `BatchDecoder` in three settings (five streams in one window, all of them cut to fit; two groups on their way at once; lookups to choose from), each with four samplings, among them one
  with top_k, top_p, min_p and penalties; and 1.5 million out of the real `Session`. Each token is held against its own known chances, in four sums whose expectation is known whatever came before, and by the two tokens
  before it. Of 56 sums the largest was off by 2.7 standard errors. The test ends with an error at 4.5; it would show a shift of 0.4 points in the best token's share;
- the first window of a reply, 400,000 tokens in short replies: it has drafts (`FNX_DS41_DRAFT_FIRST=1`), and in an engine that leaves the last rows of a prompt to it (main's `FNX_READ_TAIL`) those rows come before them,
  so that a draft's place is not its row's. An engine that refuses this with DeepSeek is asked whether it does;
- greedy streams, and all with the switch off, write what they write without it; the same seeds give the same text twice; the log beside drawn drafts changes nothing, and they stand as often as it says.

`bin/draft_odds_test` (no cards): the log's numbers against the known chances, and that it changes nothing in what is written.

On the cards, `serve/ds41/drawn.sh`, 12 minutes:

- `bin/ds41_dspark_test --draw`: greedy lanes beside drawing ones bit for bit, the card's draw against the host's, the normalizers, the law of 120,000 draws from rows of the whole vocabulary; then with DSpark's own weights
  that greedy requests keep their drafts to the bit with the switch on, and that what a draft was drawn from is still known after another group's pass has written over its rows. It prints what a pass costs with and
  without drawing;
- the lab: with the switch off the tokens of the engine before it, greedy and at temperatures; with it on the same greedy tokens, and drawn drafts that stand as often as their distributions say.
