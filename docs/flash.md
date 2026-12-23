# Mistral 5 Flash on six and eight V100s

December 2026. Nothing here has run on a card yet. Shapes come from the headers of ggml-org's MXFP4 GGUF, rates from Nano's and DeepSeek's
measurements. We have no figures on which experts Flash picks, so every speed is given for three cases: picks as uneven as Nano's, halfway to
even, and even. The first is the likeliest, the last the worst. A short run on another engine is prepared (`serve/flash/`) to replace the guess.

**State of the port:** the sizes and the file contract are written (`src/nano_model.*`, `data/flash-layout`), not compiled and not tested. No build
rule sets `FNX_FLASH` yet, and the split tables, the loader, the kernels and the chat template still know Nano only.

## In short

- **Flash would not be significantly faster than DeepSeek V4.1 Flash on this box.** With the same scheduler and assumptions, on eight cards it
  writes code 12-24% slower and prose 3-12% slower; agents get between 3% more and 33% less done. On six cards it is behind everywhere. That is the
  best of the three cases. In the other two it is slower in every row.
- **It might still finish a task sooner,** because it seems to write less: 135,000 tokens a task against DeepSeek's 235,000 by Artificial Analysis,
  both at maximum effort. We have no count of our own yet.
- **The model has to earn it first.** Nano's preview passed 73% of Aider Polyglot against Qwen's 84%, with four times Qwen's tokens. So the
  quality trial on stock llama.cpp comes before any engine work.
- **If it is built, build it on the DeepSeek branch** (PR #39). That branch already has Nano's layers in the two-stage pipeline and Nano's
  cold experts on the CPU pool. For Nano both have passed only their CPU tests; DeepSeek uses the same code on the cards.

## Flash against DeepSeek

**One method for both.** The scheduler simulation behind DeepSeek's concurrency plan, with whatever differs between the models made a parameter:
its output for DeepSeek is unchanged to the byte. DeepSeek's cold experts come from its recorded picks on 18 written prompts. Flash gets the same
sessions, each pick moved to a Flash expert of the same popularity. Placement, moving experts, server overhead and the two-plane MXFP4 kernels are
the same; each model has its own best cut between the stages.

**Checked on DeepSeek,** six cards, against tonight's measurements. Both models get the correction in every figure below.

| | Model | Measured | Correction |
|---|---|---|---|
| One stream, twelve held-out prompts, tok/s | 65.1 | 65.1 | 1.00 |
| Two, three, six streams of code, all writing | 110, 111, 132 | 87, 83, 93 | 0.84 (two pairs), 0.75, 0.71 |
| One agent with 133,000 tokens of context, reads included | 53 and 59 | 45 and 48 | 0.84 |
| Two agents | 68 | 56 and 58 | 0.84 |
| A read of 128,000 tokens, rows/s | 2,745 | 2,404 | 0.88 |

**Eight cards** (4x32 and 4x16 GB), all streams together, tok/s. Flash: picks like Nano's / halfway / even.

| Streams | DeepSeek, today's engine | Flash, today's engine | DeepSeek, new schedule | Flash, new schedule |
|---|---|---|---|---|
| Code, 1 | 100 | 84 / 73 / 51 | 111 | 84 / 76 / 51 |
| Code, 2 | 131 | 106 / 82 / 64 | 163 | 130 / 104 / 65 |
| Code, 3 | 140 | 119 / 85 / 63 | 169 | 127 / 97 / 63 |
| Code, 6 | 192 | 168 / 100 / 66 | 229 | 190 / 121 / 67 |
| Prose, 1 | 60 | 58 / 53 / 43 | 68 | 60 / 56 / 44 |
| Prose, 2 | 76 | 71 / 61 / 58 | 97 | 91 / 77 / 62 |
| Prose, 3 | 83 | 76 / 67 / 60 | 102 | 89 / 78 / 62 |
| Prose, 6 | 106 | 96 / 80 / 70 | 129 | 120 / 96 / 71 |
| Agents, 1 | 60 | 52 / 44 / 32 | 64 | 51 / 45 / 32 |
| Agents, 2 | 88 | 76 / 57 / 43 | 108 | 85 / 65 / 46 |
| Agents, 3 | 102 | 92 / 64 / 47 | 131 | 92 / 71 / 50 |
| Agents, 6 | 119 | 122 / 70 / 50 | 167 | 112 / 81 / 57 |
| One agent's turn | 2.2 s | 2.5 / 2.9 / 3.9 s | 2.0 s | 2.5 / 2.8 / 3.9 s |
| A long read, rows/s | 2,460 | 2,080 | 2,460 | 2,210 |

An agent's turn reads about 200 new tokens and writes 78 or 170. **Six cards**, today's engine, picks like Nano's: code 62-68 tok/s against
81-101, prose 39-44 against 48-57, agents 38-59 against 47-70, long reads 1,490 rows/s against 2,460. With even picks code falls to 36-41.

**Why.** Flash's strong point is real but decides nothing on eight cards:

- **Fewer experts on the CPU.** 71% of Flash's fit in VRAM, 56% of DeepSeek's. But Nano's picks are flatter: its hottest 71% take 97% of the
  picks, and so do DeepSeek's hottest 56%. Flash reads 0.19 GB of RAM for a token of code and DeepSeek 0.26, and with one stream the CPU pool is
  idle 80% of the time for either.
- **More work on the cards.** A window of code takes Flash's cards 27 ms and DeepSeek's 25.
- **Fewer tokens a window.** DeepSeek's block of five drafts gives 3.4 tokens of code and 1.9 of prose, measured. For Flash's one draft layer the
  prose and agent figures come from its author's run on another engine (jesdga95/basalt #3503, not checked by us): of every draft offered,
  40% are kept in prose, 48% in conversation and 93% in structured text. It has none for code, so that is Nano's 74%. That makes 2.7 tokens a window for
  code with three drafts and 1.4 for prose with one. With the point before, a token of code takes 10.0 ms of the cards against 7.2.
- Flash's prompts pass all 52 blocks. DeepSeek leaves out half its layers for rows far from the end.

**What could change it.** Flash against DeepSeek on eight cards, picks like Nano's, today's engine, one stream:

| | Code | Prose | Agent |
|---|---|---|---|
| As above | -16% | -3% | -15% |
| Drafts kept 10 points less often | -25% | -10% | -21% |
| Drafts kept 10 points more often | -2% | +4% | -8% |
| Kernels a fifth faster and a small draft vocabulary, for Flash alone | -5% | +6% | -7% |
| Both of the good ones | +11% | +13% | 0% |
| No expert ever in RAM | -16% | +3% | -15% |

So better routing than Nano's cannot make Flash faster for code or agents, whatever a profile shows. It would help several streams of prose, up
to +10% at two and +37% at six.

**Per finished task.** Time is tokens over speed. For one agent, Flash ends first if it writes less than 0.85 / 0.73 / 0.53 times DeepSeek's tokens
(like Nano / halfway / even). Artificial Analysis counts [135,000 output tokens a task for Flash](https://artificialanalysis.ai/models/mistral-5-0-flash)
and [235,000 for DeepSeek V4.1 Flash 1214](https://artificialanalysis.ai/models/deepseek-v4-1-flash), a ratio of 0.58; by the plain totals of that
index it is 0.79. Then Flash would take 7-32% less time with picks like Nano's, 8% more to 21% less halfway, and 9-49% more with even ones.
That is at maximum effort and on another mix of tasks, so it is a reason to count tokens on our own tasks, not a result.

## What a token needs

| | Read for one row | In all |
|---|---|---|
| Routed experts, 36 blocks of 512, 11.7 MB each | 360 picks, 4.2 GB | 215.6 GB |
| Dense matrices a stage's cards divide, with the head | 15.0 GB | 15.0 GB |
| Read whole by every card: routers, latent projections, K, V and indexer | 1.2 GB a card | 1.2 GB a card |

`tools/flash_fit.py` prints these, a window's time in pieces and the experts that fit. On Nano's own shapes it is within 6% of the measured
times of a first stage, and 12-22% too fast for a two-card second one.

## How it would run

**Stages.** One a socket, as peer access stops there: 28 to 30 blocks on the first four cards, the rest with the head and the draft block on the
other four. Between them a row is 68 KB (three streams of 5,632) through host memory. Six cards: 0-35 on four, 36-51 on two.

**Experts in VRAM.** Each stage keeps the experts picked most per byte: 71% on eight cards, 41% on six. An expert is cut by FF width to each
card's free VRAM, about 37% for a 32 GB card and 13% for a 16 GB one. DeepSeek's adaptive placement then follows the traffic.

**Cold experts on the CPU.** A MoE block reads its experts' input before its mixer, so the CPU computes beside the cards' GDP or attention
instead of after it. The first card of the stage publishes the picks after the router; the CPU's part joins the latent sum at the end of the
block. The AVX2 kernel exists (`cpu_pool`: MXFP4 against int8 rows, `relu(16 tanh(x/16))^2`, each expert split over both sockets) and needs Flash's
shape, 1,536 to 7,168 and back. No weight is requantized. A cold expert costs the CPU 0.09 ms (one row) to 0.16 (six). Copying it over a
socket's links takes 0.49, which rules out upstream's copy-on-miss cache for decode.

**K/V.** 1,280 bytes a position in each of 13 attention blocks. One copy a stage, a block's on one card, is 6.5 GB for 393,216 positions; Nano's
split does this for three cards today. GDP states take 80 MB a lane at any length.

**Drafts.** The draft block runs on the last stage, its 512 experts in VRAM. A step with the whole vocabulary takes 0.9 ms, with an eighth of it
0.4, so a draft vocabulary is worth making.

**Prompts.** Chunks of 4,096 rows through DeepSeek's bulk reader, one chunk a stage: experts few rows want go to the CPU, the others are
copied to the cards.

## What is reused

| From | Taken as it is | Changed for Flash |
|---|---|---|
| Nano | block order, residual streams, draft logic, tokenizer (the same tables) | every kernel's sizes, router, decay, loader, chat template |
| DeepSeek | stages and scheduler, CPU pool, arena, mailbox, placement, saved states | load planner, bulk prompt reader, two-plane experts (1.5 times as fast at 5-6 rows) |

DeepSeek's own layers (four mixed streams, latent attention, Engram, DSpark) give Flash nothing. Its prompt reader calls DeepSeek's kernels by
name, so it is the largest port. Upstream's Nano alone is one ring of cards, and no ring crosses the sockets: it would need the stages and
the offload written again.

## Pieces, in order

| | Piece | Size | Done when |
|---|---|---|---|
| 1 | Shapes, loader contract, logit-space router bias, decay clamp, chat template (this branch) | small | CPU tests pass, Nano's code unchanged |
| 2 | A short run on llama.cpp: picks, drafts kept, tokens an answer | small, under an hour of cards | the three cases above become one |
| 3 | Quality trial on llama.cpp | small, then a night of cards | pass@2 against 84.4% |
| 4 | CPU expert at Flash's shape, its test and benchmark (this branch) | small | bit-equal to its scalar twin, as close to exact as llama.cpp's own CPU path |
| 5 | Upstream main into the DeepSeek branch; Nano on 4+2 and with cold experts, on cards | medium | Nano's tokens as before |
| 6 | Kernels at Flash's sizes | medium | kernel tests, then logits against llama.cpp |
| 7 | Loader: uneven cuts, K/V split over four cards | medium | loads on eight cards within its plan |
| 8 | CPU experts beside the mixer, adaptive placement | medium | logits within the KL bars with 0 and 50% in RAM |
| 9 | Bulk prompt reader on Nano's layers | large | logits as the windows' |
| 10 | Draft vocabulary, server settings, front end | small | tool and picture checks |

Pieces 5 to 10 wait for the quality score. For piece 6, code that assumes Nano: the stream kernel needs widths divisible by 1,024 (Flash: 704
threads); a two-card stage's GDP output would need 1,280 threads a block; the attention output is written for 6/5/5 heads. #51's compiled V100
schedule is Nano's on three cards and stays off.

## Risks

1. **Quality.** Mistral's own card puts Flash level with DeepSeek overall and behind it on coding.
2. **Disk.** The files are 243 GB and the GPU host has 103 GB free. A run on another engine reads them once from the file server's disks, 22
   to 24 minutes; an engine under development needs a second NVMe drive.
3. **The comparison.** DeepSeek's agents measured 16% below the method's figure and six streams 29% below. Flash gets the same correction, but its
   own error may differ. Its card times rest on Nano's kernels, which have had less work than DeepSeek's.
4. **Untested base.** Nano's stages and CPU tier wait for their first run on cards (an older two-process version of the stages gained 17-22% on
   six cards with six streams), and upstream has since changed the same files (#50, #51).
5. **Exactness.** CPU and card round experts differently, so a token can change when an expert moves. DeepSeek has the same property; its
   KL bars apply.
