# DeepSeek's start: where data/expert-routes-ds41.bin comes from

`data/expert-routes-ds41.bin` says which experts are in VRAM when DeepSeek starts. The engine takes only their order from
it: a stage's cards hold as many of the first as they have room for, so one file serves any number of cards and any cut.
`FNX_EXPERT_ROUTES` loads another one.

## What it is made of

Picks this engine wrote down on 22 and 23 December 2026 (`FNX_DS41_ROUTE_LOG`; for reads `FNX_DS41_BULK_PICKS`). Nothing
comes from another project's profile, and no captured session is in it: every text is a public exercise or one of ours.

| Source | What was recorded | Weight |
|---|---|---:|
| Thinking | about 60 exercises of Aider's Polyglot benchmark, six languages, two at a time: the 213,000 windows in which the model only thinks | 1 |
| Answers | the same run: the 27,000 windows in which one of the two writes its answer | 2 |
| Code | 11 short texts, each a source of its own: the six coding tasks and `long_py` of `serve/ds41/held_prompts.py`, and `ref/ds41_{intervals,toposort,edits,code2048}.bin` | 2 in all |
| Prose | 7 short texts, each a source of its own: the six others of `held_prompts.py` (a story, a plan, a letter, German, the tides, a sum) and `long_doc` | 1 in all |
| An agent's replies | two conversations that `serve/ds41/agent_turns.py` makes from this repository's own files | 1 |
| Its short reads | the same two: what the tools answer after the first 133,000 tokens | 1 |

An expert's score is the power mean, exponent 1/4, of its shares in the sources: one that many kinds of text use a little
comes before one that a single kind uses a lot. The file has the scores in parts of 2^31. What a layer's scores lack of
that lies on its first expert, so that the layers compare by the scores themselves.

`REBUILD.sh SOURCES [OUT.bin]` uses the checked-in `serve/ds41/placement.py` to mix the source files named in the script.
Keep the recordings in a local directory. The rebuild fails if a byte differs
(sha256 cb164f4b24b5da7149daa960fd7c96547b867dda96a68b2645406163ec3e205a).

## What a kind of text costs that is missing here

Most of a start stays until the next load: only the last 32 residents of a layer may leave (`FNX_DS41_ADAPT_BACKED`). The
engine does not learn later what the file does not know. Cold experts a window for two streams of code or prose and for
one agent, on files made without the very text that is judged, and on files that have nothing of its kind:

| | six cards: kind known | kind missing | eight cards, cut 20: kind known | kind missing |
|---|---:|---:|---:|---:|
| code | 130 | 169 (+30%) | 46 | 67 (+44%) |
| an agent's replies | 114 | 163 (+43%) | 37 | 63 (+71%) |
| an agent's short read, ms of the CPU pool | 334 | 386 (+16%) | 145 | 183 (+26%) |
| prose | 116 | 126 (+8%) | 51 | 59 (+14%) |

These are replays of recorded picks, not runs on the cards. On six cards a cold expert costs about 0.16 ms between two
windows (measured, two streams that think). The agents' figures rest on two conversations that share a system prompt and
a repository, so an agent unlike them lies somewhere between the two columns.

**So when a new kind of work becomes usual, record it and make the file anew:** `FNX_DS41_ROUTE_LOG=FILE` writes down every
window's picks, `serve/ds41/placement.py` mixes them with the other sources, and `FNX_EXPERT_ROUTES` loads the result. If
the file in `data/` itself changes, `bin/tier_test placement` fails until its checksum and figures are the new file's.
