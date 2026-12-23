# Mistral 5 Flash on six and eight V100s

Design, December 2026. Nothing here has run on a card. Shapes come from the headers of ggml-org's MXFP4 GGUF, rates from Nano's and
DeepSeek's measurements, and expert routing from Nano's profile, since nobody has profiled Flash. `tools/flash_fit.py` prints every
estimate. On Nano's own shapes it is within 6% of the measured times of a first stage, and 12-22% too fast for a two-card second one.

## In short

- **Fast enough on eight cards**: about 90 tok/s for code and 75 for prose, one stream. Six cards: about 75 and 60. That is what DeepSeek
  does on six (49-113 by task) and about half of Qwen or less.
- **The model has to earn it first.** Nano's preview passed 73% of Aider Polyglot against Qwen's 84%, and wrote four times the tokens. If
  Flash writes as much, an exercise takes about nine times as long as with Qwen. So the quality trial on stock llama.cpp comes before the engine.
- **Build it on the DeepSeek branch** (PR #39), not on upstream's Nano: that branch already runs Nano's layers in the two-stage pipeline and
  Nano's cold experts on the CPU pool. For Nano both have passed only their CPU tests; DeepSeek uses the same code on the cards.

## What a token needs

| | Read for one row | In all |
|---|---|---|
| Routed experts, 36 blocks of 512, 11.7 MB each | 360 picks, 4.2 GB | 215.6 GB |
| Dense matrices a stage's cards divide, with the head | 15.0 GB | 15.0 GB |
| Read whole by every card: routers, latent projections, K, V and indexer | 1.2 GB a card | 1.2 GB a card |

## How it runs

**Stages.** One a socket, as peer access stops there: blocks 0-25 on four cards, 26-51 with the head and the draft block on the other four,
18 MoE blocks each. Between them a row is 68 KB (three streams of 5,632) through host memory. Six cards: 0-35 on four, 36-51 on two.

**Experts in VRAM.** Each stage keeps the experts picked most per byte: 68% on eight cards, 41% on six; 70 and 131 GB stay in RAM. An expert
is cut by FF width to each card's free VRAM, 37% for a 32 GB card and 13% for a 16 GB one. In those blocks the 16 GB cards take the
mixer's heads, so that all four finish together. DeepSeek's adaptive placement then follows the traffic.

**Cold experts on the CPU.** A MoE block reads its experts' input before its mixer, so the CPU computes beside the cards' GDP or attention
instead of after it. The first card of the stage publishes the picks after the router; the CPU's part joins the latent sum at the end of the
block. The AVX2 kernel exists (`cpu_pool`: MXFP4 against int8 rows, `relu(16 tanh(x/16))^2`, each expert split over both sockets) and needs Flash's
shape, 1,536 to 7,168 and back. No weight is requantized.

**K/V.** 1,280 bytes a position in each of 13 attention blocks. One copy a stage, a block's on one card, is 6.5 GB for 393,216 positions; Nano's
split does this for three cards today. GDP states take 80 MB a lane at any length.

**Drafts.** The draft block runs on the last stage, its 512 experts placed with the rest. A step with the whole vocabulary takes 0.91 ms, with an
eighth of it 0.42, so a draft vocabulary is worth making.

**Prompts.** Chunks of 4,096 rows through DeepSeek's bulk reader: experts few rows want go to the CPU, the others are copied to the cards.

## What limits it

| One stream, Nano's routing | Eight cards | Six cards |
|---|---|---|
| Window of four rows, stage by stage | 13.3 + 13.7 ms | 19.4 + 13.6 ms |
| of which the CPU pool is busy | 6.4 ms | 22.6 ms |
| Picks that are cold | 5% | 18% |
| RAM read a row, at 130 GB/s | 0.20 GB, 1.5 ms | 0.73 GB, 5.6 ms |
| Code / prose | 93 / 74 tok/s | 77 / 63 tok/s |
| Prompts, one chunk / long | 1,600 / 3,100 tok/s | 1,300 / 2,100 tok/s |
| **Code if Flash routes evenly (worst case)** | **58 tok/s** | **38 tok/s** |

- **Eight cards: the cards.** A one-row window takes 16 ms: 7 read dense weights, 5.3 are launches and ring hops. Cheapest gain: divide the
  routers and latent projections every card now reads whole, about 1 ms.
- **Six cards: RAM.** The pool works two thirds of the window, so a second stream adds little.
- A cold expert costs the CPU 0.09 ms (one row) to 0.16 (six). Copying it over a socket's links takes 0.49, which rules out upstream's
  copy-on-miss cache for decode.

## What is reused, and the alternatives

| From | Taken as it is | Changed for Flash |
|---|---|---|
| Nano | block order, residual streams, draft logic, tokenizer (the same tables) | every kernel's sizes, router, decay, loader, chat template |
| DeepSeek | stages and scheduler, CPU pool, arena, mailbox, placement, saved states | load planner, bulk prompt reader, two-plane experts (1.5 times as fast at 5-6 rows) |

**Extending DeepSeek's pipeline** is therefore this design, with Nano's layers in it. DeepSeek's own layers (four mixed streams, latent attention,
Engram, DSpark) give Flash nothing. Its prompt reader calls DeepSeek's kernels by name, so it is the largest port.

**Upstream's Nano alone** is one ring of cards, and no ring crosses the sockets. It would need the stages and the offload written again.

## Pieces, in order

| | Piece | Size | Done when |
|---|---|---|---|
| 1 | Shapes, loader contract, logit-space router bias, decay clamp (this branch) | small | CPU tests pass, Nano's code unchanged |
| 2 | CPU expert at Flash's shape, its test and benchmark (this branch) | small | bit-equal to its scalar twin, as close to exact as llama.cpp's own CPU path |
| 3 | Quality trial on llama.cpp, recording Flash's routing | small, then a night of cards | pass@2 against 84.4% |
| 4 | Upstream main into the DeepSeek branch; Nano on 4+2 and with cold experts, on cards | medium | Nano's tokens as before |
| 5 | Kernels at Flash's sizes | medium | kernel tests, then logits against llama.cpp |
| 6 | Loader: uneven cuts, BF16 stream mixes, K/V split over four cards | medium | loads on eight cards within its plan |
| 7 | CPU experts beside the mixer, adaptive placement | medium | logits within the KL bars with 0 and 50% in RAM |
| 8 | Bulk prompt reader on Nano's layers | large | logits as the windows' |
| 9 | Draft vocabulary, server settings, front end | small | tool and picture checks |

For piece 5, code that assumes Nano: the stream kernel needs widths divisible by 1,024 (Flash: 704 threads); a two-card stage's GDP output would
need 1,280 threads a block; the attention output is written for 6/5/5 heads. #51's compiled V100 schedule is Nano's on three cards and stays off.

## Risks

1. **Quality**, above. Mistral's own card puts Flash level with DeepSeek overall and behind it on coding.
2. **Disk.** The files are 243 GB and gpu-server has 103 GB free. From the tank's disks a load takes 20 minutes or more, against 4 for
   DeepSeek. That is bearable for the trial, not for building an engine.
3. **Routing.** If Flash spreads its picks evenly, six cards are out and eight lose a third. The trial's routing profile answers this
   before any kernel is written.
4. **Untested base.** Nano's stages and CPU tier wait for their first run on cards (an older two-process version of the stages gained 17-22% on
   six cards with six streams), and upstream has since changed the same files (#50, #51).
5. **Exactness.** CPU and card round experts differently, so a token can change when an expert moves. DeepSeek has the same property; its
   KL bars apply.

## To decide

- Where 243 GB can live: a new NVMe drive, or another model's files moved off for the length of the project.
- Whether pieces 4 to 9 wait for the trial's score. I recommend that they do.
