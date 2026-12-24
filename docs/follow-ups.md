# Known and not done yet

What the pull requests that came into main with #54 (2026-12-23) left open: #35, #36, #38, #42, #45 and #50; and #41 and #51 after them. A
line goes when its work is in main.

## In a pull request already

| What | What it costs today | Where |
| --- | --- | --- |
| A start-up can hang: a kernel file is loaded for the first time while another card waits for this one. Likely cause of the hang of 2026-12-18 | rare. The silence limit does not see it, as no request is waiting yet | #51 |
| A lost word between two cards: every further wait of that window runs into its own time limit of about 2.9 s | some 40 minutes until such a window fails, by count, never seen | #51 |
| The lane's own conversation goes into the cache before there is room for the one that comes back | one conversation read again, now and then | #56 |

## The front end

| What | What it costs today | From |
| --- | --- | --- |
| The give-way estimate (`"giveway_new_tokens"`) counts a beginning that another stream still uses as already read | waiting time: a request may step back for one that then has a long read of its own. #44 changes this for DeepSeek | #54 |
| Until its first progress line a read counts by its whole prompt for the give-way, so a short one can give way to another. #44 has the fuller rule for DeepSeek (67caad5) | a turn a little later, twice at most | #41 |
| How often a read gives way is a fixed number, two. #44 makes it a setting (`giveway_times`) | the third turn of a chat waits for the rest of a long read, 13 s in a replayed session | #41 |
| What counts as held although it is gone: a chat under 1,024 tokens, which the engine drops without saying so; one evicted just before its answer is noted; one whose eviction stood in a log that was cut and had grown past the reader's place again by the next look (an inode or a generation would tell); and what a request reckoned before the engine was started again | one needless give-way, two at most | #41 |
| Two requests of one chat that end at the same moment can push another chat out of the list of those held | that chat's next turn waits for a long read, as before #41 | #41 |
| A tool call cut in the middle by the model's own stop token ends like a whole reply, its arguments left open | open question: what should a client get for half a tool call? | #45 |
| A streamed tool call that breaks off after stray text before its first `<parameter=` closes as `{}`; the reply that is not streamed still finds the parameter | the two ways disagree in a rare case | #42 |
| An engine with slots replaced by one without: a late request of the old one can overwrite the last reply's figures | wrong usage numbers for one reply | #45 |
| ... and requests that queued meanwhile go one after another once slots are back | one wait for a whole reply, once | #45 |
| A clean-up that fails with something unexpected keeps the control lines. It should end the engine, then give them back in a `finally` | none known: nothing that can raise there is known | #45 |
| A prompt that the engine holds whole in its cache counts in full for the silence limit, until a progress line comes | an engine that hangs right then is noticed late: 386 s for 133,000 tokens | #45 |

## Speed with several agents

From Flash-Next on eight V100s (two processes of four cards, 26/22) under an agents' benchmark on 2026-12-24: conversations of 135,000 tokens, turns of
some 360 new tokens and 86 written. Three agents get 5,763 turns an hour done, six no more than 6,200.

| What | What it costs today | A way |
| --- | --- | --- |
| A short read stands alone on the cards, and they compute only 19 to 28% of its time: the host's launches and the ways between the cards are the rest | 331 ms a turn, 57% of the time with six agents. The others wait meanwhile | such a read as one recorded graph, a few sizes, its sums straight to every card (`FNX_PF_SUM`); or the next agent's read on the first stage while this one is on the last |
| A window whose lanes and rows had no graph lately records one | 35% of the windows with six agents, 6 ms each in either process | the graph's few addresses of a lane changed in place (`cudaGraphExecKernelNodeSetParams`) when only the lanes differ: about 14% by a replay of the log. Or eight graphs a size, about half, for some 240 MiB a card |
| The first window after a read runs for its lane alone | about 20 ms a turn | its rows in the next window of all |

## Settings

| What | What it costs today | From |
| --- | --- | --- |
| Only `serve/sfnx.json` keeps room for the picture encoder to start again. `serve/sfnx-fnx.json`, `-gap` and `-4card` do not | after a restart of the encoder, pictures are read on the CPU | #42 |

## Accuracy

| What | What it costs today | From |
| --- | --- | --- |
| Decode's IQ3_XXS and IQ2_S products (llama.cpp's `vec_dot_*` in `src/kernels.cu`, `vdot`) cut the scaled sum of 32 values to a whole number, towards zero; the prompt path has it exact (`src/xs_units.hpp`) | under 1 on a sum in the thousands, far below what rounding the activations to 8 bits does to it. Only UD-IQ4_XS has these types (31 layers), UD-Q4_K_XL none. A fix changes every bit of UD-IQ4_XS's windows, and its bases with them | the DeepSeek Q2 port |

## Not run on the cards

- Eight cards (`serve/sfnx-8card.json`).
- `tools/lab.sh exact` on long64, `bin/topk_test`.
- The silence limit has only ended stand-ins, never an engine that really hung.

## Not held by a test

In `src/`: the count of embedded rows in `prefill_pass`, the waits after copies on a card's default stream, the page table's copy on the
windows' stream, and the 2 MiB pages of a saved state. The runs on the cards went through all of them.

## Known limits that stay

- **`FNX_RING_DIRECT` and llama.cpp:** two of four texts are slightly over the bar (code1 7.0e-4 for 6.1e-4, edit1 8.8e-6 for 5.2e-6). Over
  nine texts its sums are no farther from exact ones than the ring's ([docs/verification.md](verification.md), "Two processes").
- **A state's last draft row** was made with the token that came next in its time. A prompt that goes on differently there gets it too, and
  its first drafts may be worse. The output is not, as a draft counts only where the model accepts it.
