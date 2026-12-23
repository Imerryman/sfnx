# Mistral 5 Flash on six and eight V100s

December 2026. Nothing here has run on a card yet. Shapes come from the headers of ggml-org's MXFP4 GGUF, rates from Nano's and DeepSeek's
measurements. We have no figures on which experts Flash picks, so every speed is given for three cases: picks as uneven as Nano's, halfway to
even, and even. The first is the likeliest, the last the worst. A short run on another engine is prepared (`serve/flash/`) to replace the guess.

**State of the port:** the sizes, the file contract, the router's and the decay's formulas, the tokenizer pack and the tools for a small test model
are written and pass their checks on a CI machine, on upstream and on the DeepSeek branch. The kernels and the engine still know Nano only. The
checklist below says what comes next.

## In short

- **Flash would not be significantly faster than DeepSeek V4.1 Flash on this box.** With the same scheduler and assumptions, on eight cards it
  writes code 15-25% slower and prose 6-19% slower; agents get between 2% more and 33% less done. On six cards it is behind everywhere. That is the
  best of the three cases. In the other two it is slower in every row.
- **It might still finish a task sooner,** because it seems to write less: 135,000 tokens a task against DeepSeek's 235,000 by Artificial Analysis,
  both at maximum effort. We have no count of our own yet.
- **The model has to earn it first.** Nano's preview passed 73% of Aider Polyglot against Qwen's 84%, with four times Qwen's tokens. So the
  quality trial on stock llama.cpp comes before any engine work.
- **If it is built, build it on the DeepSeek branch** (PR #39). That branch has Nano's layers on two stages, and Nano's cold experts on the CPU
  pool, but not both at once, and Flash needs both. It keeps a full copy of the K/V on every card, which Flash cannot afford. Those two come
  first, proven on Nano.

## Flash against DeepSeek

**One method for both.** The scheduler simulation behind DeepSeek's concurrency plan, with whatever differs between the models made a parameter:
its output for DeepSeek is unchanged to the byte. DeepSeek's cold experts come from its recorded picks on 18 written prompts. Flash gets the same
sessions, each pick moved to a Flash expert of the same popularity. Placement, moving experts, server overhead and the two-plane MXFP4 kernels are
the same; each model has its own best cut between the stages.

**Checked on DeepSeek,** six cards, against measurements from the night of 22 to 23 December. Both models get the correction in every figure below.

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
| Code, 1 | 100 | 82 / 70 / 49 | 111 | 84 / 73 / 49 |
| Code, 2 | 131 | 105 / 78 / 58 | 163 | 128 / 97 / 61 |
| Code, 3 | 140 | 116 / 79 / 57 | 169 | 126 / 91 / 57 |
| Code, 6 | 192 | 162 / 91 / 60 | 229 | 185 / 108 / 61 |
| Prose, 1 | 60 | 56 / 51 / 42 | 68 | 59 / 53 / 42 |
| Prose, 2 | 76 | 69 / 57 / 56 | 97 | 87 / 74 / 59 |
| Prose, 3 | 83 | 72 / 63 / 57 | 102 | 84 / 73 / 58 |
| Prose, 6 | 106 | 85 / 72 / 63 | 129 | 106 / 85 / 65 |
| Agents, 1 | 60 | 51 / 43 / 31 | 64 | 51 / 44 / 31 |
| Agents, 2 | 88 | 75 / 55 / 41 | 108 | 84 / 62 / 44 |
| Agents, 3 | 102 | 91 / 60 / 44 | 131 | 90 / 67 / 47 |
| Agents, 6 | 119 | 121 / 66 / 46 | 167 | 112 / 76 / 52 |
| One agent's turn | 2.2 s | 2.5 / 2.9 / 4.1 s | 2.0 s | 2.5 / 2.9 / 4.1 s |
| A long read, rows/s | 2,460 | 2,080 | 2,460 | 2,210 |

An agent's turn reads about 200 new tokens and writes 78 or 170. **Six cards**, today's engine, picks like Nano's: code 60-65 tok/s against
81-101, prose 39-43 against 48-57, agents 38-57 against 47-70, long reads 1,490 rows/s against 2,460. With even picks code falls to 36-40.

**Why.** Flash's strong point is real but decides nothing on eight cards:

- **Fewer experts on the CPU.** 68% of Flash's fit in VRAM, 56% of DeepSeek's. But Nano's picks are flatter: its hottest 68% take 97% of the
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
| As above | -17% | -6% | -15% |
| Drafts kept 10 points less often | -26% | -11% | -22% |
| Drafts kept 10 points more often | -4% | +1% | -9% |
| Kernels a fifth faster and a small draft vocabulary, for Flash alone | -7% | +2% | -8% |
| Both of the good ones | +8% | +9% | -1% |
| No expert ever in RAM | -16% | +3% | -15% |

So better routing than Nano's cannot make Flash faster for code or agents, whatever a profile shows. It would help several streams of prose, up
to +10% at two and +36% at six.

**Per finished task.** Time is tokens over speed. For one agent, Flash ends first if it writes less than 0.85 / 0.71 / 0.51 times DeepSeek's tokens
(like Nano / halfway / even). Artificial Analysis counts [135,000 output tokens a task for Flash](https://artificialanalysis.ai/models/mistral-5-0-flash)
and [235,000 for DeepSeek V4.1 Flash 1214](https://artificialanalysis.ai/models/deepseek-v4-1-flash), a ratio of 0.58; by the plain totals of that
index it is 0.79. Then Flash would take 7-32% less time with picks like Nano's, 11% more to 18% less halfway, and 14-55% more with even ones.
That is at maximum effort and on another mix of tasks, so it is a reason to count tokens on our own tasks, not a result.

## What a token needs

| | Read for one row | In all |
|---|---|---|
| Routed experts, 36 blocks of 512, 11.7 MB each | 360 picks, 4.2 GB | 215.6 GB |
| Dense matrices a stage's cards divide, with the head | 15.0 GB | 15.0 GB |
| Read whole by every card: routers, latent projections, K, V and indexer | 1.2 GB a card | 1.2 GB a card |

`tools/flash_fit.py` prints these, a window's time in pieces and the experts that fit. On Nano's own shapes it is within 6% of the measured
times of a first stage, and 12-22% too fast for a two-card second one. The table above comes from the simulator, which divides each block's dense
work evenly over a stage's cards.

## How it would run

**Stages.** One a socket, as peer access stops there: 28 to 30 blocks on the first four cards, the rest with the head and the draft block on the
other four. Between them a row is 68 KB (three streams of 5,632) through host memory. Six cards: 0-35 on four, 36-51 on two.

**Experts in VRAM.** Each stage keeps the experts picked most per byte: 68% on eight cards, 41% on six. The rest, 70 or 131 GB, is in RAM. An
expert is cut by FF width to each card's free VRAM, about 36% for a 32 GB card and 14% for a 16 GB one. DeepSeek's adaptive placement then
follows the traffic.

**Cold experts on the CPU.** A MoE block reads its experts' input before its mixer, so the CPU computes beside the cards' GDP or attention
instead of after it. The first card of the stage publishes the picks after the router; the CPU's part joins the latent sum at the end of the
block. The AVX2 kernel exists (`cpu_pool`: MXFP4 against int8 rows, `relu(16 tanh(x/16))^2`, each expert split over both sockets) and needs Flash's
shape, 1,536 to 7,168 and back. No weight is requantized. A cold expert costs the CPU 0.09 ms (one row) to 0.16 (six). Copying it over a
socket's links takes 0.49, which rules out upstream's copy-on-miss cache for decode.

**K/V and states.** 1,280 bytes a position in each of 13 attention blocks. One copy a stage, a block's on one card, is 6.5 GB for 393,216
positions; a copy on every card, as the DeepSeek branch keeps Nano's, would be 52 GB and leave room for 47% of the experts instead of 68%. A
lane's GDP states and conv rows take 79 MB at any length. They cannot be cut back, so a reply that is cut needs a checkpoint.

**Drafts.** The draft block runs on the last stage, its 512 experts in VRAM. Flash's has no norm of its own for the routed path, so the order
changes. With x = eh · [rms(e) · enorm, rms(h) · hnorm], e the next token's embedding and h the last hidden state:

    r   = x + attention(rms(x) · attn_norm)
    y   = rms(r) · ffn_norm                         read by the router, latent_down and the shared expert alike
    out = r + shared(y) + latent_up(rms(sum of w · expert(latent_down · y)) · routed_norm)      the head reads rms(out) · shared_head_norm

Nano's experts run beside the attention; these can only start after it. A step with the whole vocabulary takes 0.9 ms, with an eighth of it 0.4,
so a draft vocabulary is worth making.

**Prompts.** Chunks of 4,096 rows through DeepSeek's bulk reader, one chunk a stage: experts few rows want go to the CPU, the others are
copied to the cards.

## What is reused

| From | Taken as it is | Changed for Flash |
|---|---|---|
| Nano | block order, residual streams, draft logic, tokenizer pack and chat template, output parser | every kernel's sizes, router, decay, the draft block's order, loader |
| DeepSeek | stages and scheduler, CPU pool, arena, saved states | a mailbox and a K/V copy a stage for Nano's layers, load planner, bulk prompt reader, expert moves and two-plane experts without a gate |

DeepSeek's own layers (four mixed streams, latent attention, Engram, DSpark) give Flash nothing. Its prompt reader calls DeepSeek's kernels by
name, so it is the largest port. Upstream's Nano alone is one ring of cards, and no ring crosses the sockets: it would need the stages and
the offload written again. Nothing is taken from project-maya or basalt: maya's engine for this model has licence terms of its own, for ports too.

## The port, step by step

Reviewed on 2026-12-23 from two sides, against the DeepSeek branch at c0280e51 and upstream at b41a229. I checked every line named here. Sizes: S up to
a day, M a few days, L a week or more.

| | Step | Files | Proof | Waits for |
|---|---|---|---|---|
| 1 | Sizes, file contract, logit bias and decay floor, tokenizer pack. *Written* (S) | `nano_model.hpp`, `nano_math.hpp`, `model.hpp`, `card_split.hpp`, `model.cpp`, `data/flash-layout`, `data/tokenizer-flash`, `flash.mk` | `flash_contract_test`, `flash_math_test` against llama.cpp's operators, `test_flash_pack`; Nano's kernels the same PTX as before. All passed | nothing |
| 2 | A test model of five blocks: 0-4, the draft block, embeddings, head. Every kind of block in 23.1 GB. *Written* (S) | `tools/gguf_cut.py`, `FNX_FLASH_BLOCKS=5` | llama.cpp's streams after blocks 0-4 are the whole model's. Passed on a small random model | 23 GB of room on the GPU host |
| 3 | llama.cpp's reference values: streams, picks with the gap to the eleventh, the indexer's rows, logits, the draft chain, the GDP state. *Written* (S) | `tools/flash_ref.cpp` | two chunk sizes agree: to the bit on a small random model. CPU against cards gives the bar (Nano's KL: 3.3e-3 to 3.8e-3) | step 2 |
| 4 | **The quality score**, on llama.cpp (S, then a night of cards or two) | `serve/flash/quality.sh` | right within two tries: Qwen has 84.4%, DeepSeek its own on the same order | a llama.cpp build; the cards |
| 5 | Upstream into the DeepSeek branch: 75 conflicts in 18 files (M) | `nano_engine.cu`, `nano_kernels.cu`, `nano_prefill.cu`, `model.cpp`, `batch.cpp`, `session.cpp`, `Makefile` and others. Leave out what is made for Nano on three cards: `nano_v100/`, `nano_shared.cuh`, `nano_index_peer`, `nano_replica.cuh` | Nano's CPU tests, then its tokens on cards as before | PR #38 and #39 |
| 6 | One K/V copy and one CPU mailbox a stage, on Nano (M) | `nano_engine.cu:507` (every card holds every slot), `model.cpp:1266` (refuses stages with CPU experts), `nano_tier.*`; the pattern is `ds41_tier.cu:222` | Nano on 4+2 cards with cold experts, within its KL bar | step 5; six cards |
| 7 | Nano's kernels at Flash's sizes, the table below (M) | `nano_kernels.cu` | compiles; each against its scalar twin, on one card of each size | step 5; one card |
| 8 | The draft block's order (S) | `nano_engine.cu:1032` | draft logits at three depths against step 3 | step 7 |
| 9 | Experts without a gate, and moving them (M) | `cpu_pool_test.cpp:2059` (add 1,536 to 7,168), `ds41_adapt.cpp:47` and `ds41_bulk.cu:617` (assume three matrices), the features behind `FNX_DS41` in `engine_stages.cu`, new two-plane kernels: 48 blocks a row, four rows a warp | the CPU's expert as close to exact as llama.cpp's own CPU path; the pool's benchmark at this shape | step 6 |
| 10 | Loader: experts cut by each card's free VRAM for Nano's layers, GDP heads even, dense weights first (M) | `model.cpp`, `card_split.hpp`, the load planner | the five blocks load on four cards within the plan | steps 5, 7 |
| 11 | **Five blocks on four cards** (S) | `tools/` | block outputs, logits, drafts and state against step 3 | steps 3, 7, 8, 10 |
| 12 | The whole model on eight cards, then with more experts in RAM (M) | | the same bar; then 0 and 50% in RAM agree | step 11; the files on a fast drive; step 4's score |
| 13 | Bulk prompt reader for Nano's layers (L) | `ds41_bulk.cu`, `nano_prefill.cu`; upstream's cache-only draft fill (`nano_prefill.cu:38` there) | state and logits as the windows leave them | step 12 |
| 14 | Draft vocabulary, server settings, front end, pictures (M) | `model.cpp:1393` (refuses one for Nano), `serve/sfnx-nano.json`, `front/` | tool and picture checks; a next turn that starts with the ids the model wrote | step 12 |

**What breaks in Nano's kernels at Flash's sizes** (step 7). `make -f flash.mk kernels` stops at the streams, then at the indexer's scores, and
upstream also at the attention output. GDP steps, the K/V store, the top 2,048, the experts and the Q8_0 matrices take any width.

| Kernel | Line, DeepSeek branch / upstream | Breaks because | Fix |
|---|---|---|---|
| The three streams | 95 / 118 | 1,024 threads, and 5,632 is not a multiple | 704 threads |
| Indexer scores | 708 / 906 | 16 rows x 8 heads x 128 are 64 KB of fixed shared memory; a block has 48 | 8 rows a block |
| GDP output, prompts | 1201 / 1682 | 64 threads a head: at most 16 heads a card | nothing on four cards, 10 heads each; a second block on two, 20 each |
| Attention, prompts | 1243 / 1772 | 8 heads a card | all 32 on the card that holds the block, in tiles |
| Attention output | none / 674, 1732 | written for 16 heads on three cards | leave out |

**The two formulas** (step 1, `nano_math.hpp`). The router takes the ten highest of logit + bias; their weights are the sigmoids of the logits, without the
bias, over their sum, times 3.16. The decay is exp(clamp(softplus(alpha + dt) · a, -20, 0)). A decay of e^-20 is 2e-9, so logits would not show a
missing floor: the kernel needs its own test.

**Where the files live.** The GPU host has room for the small model, not for 243 GB, and no free slot for a second drive. The file server's own NVMe drive has the room
and would serve the files in about four minutes instead of 22 to 24; it also carries other machines' disks, so that is the owner's decision.

**Not open:** the chat template. Four shapes of conversation render differently by the GGUF's template and by Nano's, which mirrors Mistral's own
library (a picture after its text, an answer ending in a space, the same before a call, thinking sent as `reasoning`). The pack takes Nano's.

**Where I differ from the reviews.** The head split they fault, none for a stage's wide cards, was only in `flash_fit.py`'s printed times; the table's simulator
divides dense work evenly. They advise 4/4/16/16. The engine keeps one split for all of a card's blocks (`CardW::ngh`), so that also slows the 16 GDP blocks
without experts. By the corrected tool a window of four rows takes 28.8 ms with it and 29.1 with 10 heads each, one row 16.2 and 16.0, a
prompt chunk the same. So heads can stay even, which needs no code.

## Risks

1. **Quality.** Mistral's own card puts Flash level with DeepSeek overall and behind it on coding.
2. **Disk.** The files are 243 GB and the GPU host has 101 GB free. A run on another engine reads them once from the file server's disks, 22
   to 24 minutes; an engine under development needs a faster home for them.
3. **The comparison.** DeepSeek's agents measured 16% below the method's figure and six streams 29% below. Flash gets the same correction, but its
   own error may differ. Its card times rest on Nano's kernels, which have had less work than DeepSeek's.
4. **Untested base.** Nano's stages and CPU tier wait for their first run on cards (an older two-process version of the stages gained 17-22% on
   six cards with six streams), refuse to run together, and upstream has since changed the same files (#50, #51).
5. **Exactness.** CPU and card round experts differently, so a token can change when an expert moves. DeepSeek has the same property; its
   KL bars apply.
