# DeepSeek V4.1 Flash 1214: the model taken apart

What one token goes through, what it costs on our eight V100s, and which speed-ups follow from how this model is built.

- **Part 1** is the model and how the engine runs it. **Part 2** is the bill: bytes, arithmetic and time per operation. **Part 3** ranks what to change. **Part 4** is how the model behaves on real text.
- **Marks:** **m** measured, **r** replayed on recordings, **d** derived by arithmetic from code or measurements, **g** guess. Part 1 is read from the code, the file's headers and the public
  configuration unless marked.
- **State:** branch `ds41/main-20261223` (c48df96), with #48, #66 and #70 where named; file UD-Q4_K_XL; eight V100s in two stages of four cards, layers 0-19 and 20-39; 2026-12-24.
- **Words:** a *row* is one token of a window. A *window* is one pass over the last token and its drafts. A *cold* expert is one that lies in RAM and is computed by the CPU. A *stage* is four cards that share every one of their layers.

## In plain words

1. **The model is wide, not deep.** 40 layers, each with attention and a choice of 6 out of 384 experts. One token reads about 12 GB of weights, over a third of it routed experts.
2. **Attention is cheap here, by design.** Each token leaves one row of 512 numbers that serves as key and value for all 64 heads. A layer looks at the last 128 tokens in full and at no more than 512 older places, which a small
   index picks. Only the index grows with the length of the conversation.
3. **Only four layers write the long memory:** 2, 8, 14 and 20. After layer 20 nothing is added to it. So most of a long prompt is finished half way up; only its last 2,414 tokens go on, fewer with every layer.
4. **Four copies of the token's state travel side by side** (hyper-connections). Each half layer reads a mix of them and writes back to all four. That mixing costs little arithmetic, but it needs whole rows on every card.
5. **Each layer is a chain:** attention needs what the layer before has finished, the experts need what attention has finished. The cards must add up their parts twice a layer, 80 times a token. The model leaves no way around that.
6. **For one to four tokens at a time the cards are mostly not limited by arithmetic or memory** but by starting some 20 small programs a layer and by waiting for each other. From about six tokens on, the experts' bytes dominate.

## Part 1: the anatomy

### 1.1 One token's way

```mermaid
flowchart TD
  T[token number] --> E[embedding, 5120 numbers]
  E --> S[copied into 4 streams]
  S --> A1
  subgraph L [one layer, 40 times]
    A1[boundary: mix the streams, read x] --> AT[attention: window of 128 rows + up to 512 picked rows]
    AT --> SA((sum over 4 cards))
    SA --> B2[boundary: write back, mix, read x]
    B2 --> R[router: 6 of 384]
    R --> G[experts on the cards]
    R --> C[cold experts on the CPU]
    B2 --> SH[shared expert]
    G --> SF((sum over 4 cards))
    SH --> SF
    SF --> ADD[add the CPU's part]
    C --> ADD
  end
  ADD --> A1
  ADD --> H[head: collapse the streams, 129280 scores]
  H --> N[next token]
  EN[Engram rows from the last 4 tokens] --> A1
```

Engram enters before layers 1 and 14 only.

**Start.** The token's embedding (5,120 values, `token_embd`, Q8_0) is copied into four streams: the state X is 4 x 5,120 fp32 values, 80 KB a row. A mixing vector `pre` starts as (1, 0, 0, 0).

**Each layer** has two halves, attention and experts, with the same frame. y is what the half before has produced:

| Step | Formula | Weights read |
|---|---|---|
| write | X'[k] = post[k] y + sum over j of comb[j][k] X[j] | none |
| mix | m = W_hc X' / rms(X'), 24 numbers; from them, scaled and shifted by learned numbers, the *next* `pre` (4, sigmoid), `post` (4, 2 x sigmoid), `comb` (4 x 4, softmax, then 20 Sinkhorn rounds until rows and columns sum to 1) | 24 x 20,480 fp32, 2.0 MB |
| read | x = norm * rmsnorm(sum over k of pre_before[k] X'[k]) | 5,120 fp32 |

`pre_before` is the one computed a half layer *earlier*. The mixing numbers made at a boundary are therefore not needed for its own read, only for the next write.

**Attention** (sizes of the whole layer; a card has two of the eight output groups, 16 heads):

| Step | Formula | Tensor, Q8_0 | MB | Split over cards |
|---|---|---|---:|---|
| query down | r = rmsnorm(q_a x) | 5,120 → 1,280 | 7.0 | every card all |
| query up | q = rope(q_b r), 64 heads x 512 | 1,280 → 32,768 | 44.6 | by heads |
| the row | kv = fp8(rope(rmsnorm(kv x))) | 5,120 → 512 | 2.8 | every card all |
| attend | per head: weights exp(q.row / sqrt 512) over the rows and one learned sink; o = weighted sum of the *same* rows | sinks, 64 | - | by heads |
| output down | z = o_a fp8(rope back(o)), 8 groups of 8 heads | 4,096 → 1,024 a group | 35.7 | by groups |
| output up | y = o_b z | 8,192 → 5,120 | 44.6 | by columns, so the cards' parts are added |

Only 64 of the 512 dimensions are rotary. Rotary base 10,000 without YaRN in layers 0 and 1; 160,000 with YaRN x16 in the others.

**Experts:**

| Step | Formula | Tensor | MB | Split |
|---|---|---|---:|---|
| router | s = sqrt(softplus(W x)); the 6 largest of s + bias; weights s / sum x 1.5 | 384 x 5,120 fp32 | 7.9 | every card all (#48 shares it) |
| routed expert, six a row | down(silu(min(g, 10)) * clamp(u, 10) * weight), g = gate x, u = up x | 3 x 5,120 x 2,304 MXFP4 | 18.8 each | by FF rows |
| shared expert | the same with weight 1 | 3 x 5,120 x 2,304 Q8_0 | 37.6 | by FF rows |

The FF rows are dealt by memory: 832 / 832 / 320 / 320 on the first stage, 608 / 928 / 384 / 384 on the second, where the drafter takes 9.9 GB of the first card.

**End.** After layer 39 the last write is folded in, the streams collapse with the last `pre`, one norm, and the head (129,280 x 5,120 Q8_0, 703 MB, a quarter a card) scores every token.

A token reads 40 x (134.6 + 37.6 + 7.9 + 3.9 + 112.8) MB, about 11.9 GB, plus 0.7 GB for the head (d).

### 1.2 Attention, exactly

- **Window:** every layer keeps its own last 128 rows, each 544 bytes (512 fp8 codes and 16 scales). The engine's ring has 256 places, so that drafted rows do not push out rows still needed.
- **Long memory:** compressed rows of 288 bytes (fp4 in groups of 16) with an index key of 68 bytes. They are written at four *source* layers and read by the layers behind:

| Layers | Read the rows of | Ratio | Rows for 133,000 tokens |
|---|---|---|---:|
| 0-1 | none, window only | - | 0 |
| 2-7 | 2 | two tokens to one, a learned softmax a channel | 66,500 |
| 8-13 | 8 | two to one | 66,500 |
| 14-19 | 14 | two to one | 66,500 |
| 20-39 | 20 | one to one | 133,000 |

- **Picks:** the *index sources* 2, 8, 14, 20, 24, 28, 32 and 36 score rows: score(j) = sum over 32 heads of w_h max(0, q_h . key_j) / 64. The best 512 are taken, and all layers up to the next index source attend to those same 512.
  Each index source has its own query and weights, the keys are those of the K/V source.
- **Two steps from layer 20 on:** 20 also keeps its best 2,048 blocks of 8 rows (the newest block always). 24, 28, 32 and 36 score only inside those, 16,384 rows at the most, whatever the context.
- **What grows with the context:** the scores of 2, 8, 14 (half a key a token) and 20 (one key a token). Everything else is constant: at most 640 rows and a sink a query.
- **Memory a token:** 534 bytes on each card of the first stage, 356 on each of the second. A conversation's other state has a fixed size: 40 windows of 128 rows are 2.8 MB. A point to return to costs that much and no copy of the
  long memory, which is only ever added to.

**Why a long prompt is mostly done at layer 20.** Above it no layer writes compressed rows, so rows meet only in the windows of 128. What comes after a prompt sees 128 rows of layer 39, those need 127 more of layer 38, and so on: layer l
needs the last 128 + 127 (39 - l) rows: 2,414 at layer 21. A row further back leaves its row and key at layer 20 and stops. For a prompt of 133,000 tokens 98% of the rows go through 21 layers and not 40. A read of 190 tokens saves
almost nothing by this. DeepSeek's public pages give no reason for the choice of layer 20.

### 1.3 The layers aren't alike

Dense weights without routed experts, all cards together. "On the cards" is the start file's choice at 4,392 + 3,961 experts. Card time: critical path over the four cards with #48's eight settings, short context (m).

| Layer | Kind | Ratio | Compressed rows from | Picks from | Also | Dense weights, MB | On the cards, of 384 | Card time without the CPU, us: 1 row / 5-6 rows |
|---:|---|---:|---:|---:|---|---:|---:|---:|
| 0 | window only | - | - | - |  | 172 | 251 | 389 / 673 |
| 1 | window only | - | - | - | Engram before it | 339 | 300 | 384 / 752 |
| 2 | source of K/V and picks | 2 | 2 | 2 |  | 184 | 231 | 385 / 660 |
| 3 | reader | 2 | 2 | 2 |  | 172 | 222 | 294 / 555 |
| 4 | reader | 2 | 2 | 2 |  | 172 | 238 | 304 / 566 |
| 5 | reader | 2 | 2 | 2 |  | 172 | 238 | 289 / 545 |
| 6 | reader | 2 | 2 | 2 |  | 172 | 192 | 283 / 541 |
| 7 | reader | 2 | 2 | 2 |  | 172 | 242 | 290 / 532 |
| 8 | source of K/V and picks | 2 | 8 | 8 |  | 184 | 185 | 361 / 636 |
| 9 | reader | 2 | 8 | 8 |  | 172 | 211 | 284 / 538 |
| 10 | reader | 2 | 8 | 8 |  | 172 | 169 | 272 / 536 |
| 11 | reader | 2 | 8 | 8 |  | 172 | 213 | 278 / 560 |
| 12 | reader | 2 | 8 | 8 |  | 172 | 209 | 306 / 625 |
| 13 | reader | 2 | 8 | 8 |  | 172 | 221 | 291 / 570 |
| 14 | source of K/V and picks | 2 | 14 | 14 | Engram before it | 351 | 189 | 431 / 684 |
| 15 | reader | 2 | 14 | 14 |  | 172 | 234 | 299 / 569 |
| 16 | reader | 2 | 14 | 14 |  | 172 | 190 | 270 / 547 |
| 17 | reader | 2 | 14 | 14 |  | 172 | 207 | 272 / 557 |
| 18 | reader | 2 | 14 | 14 |  | 172 | 200 | 273 / 534 |
| 19 | reader | 2 | 14 | 14 |  | 172 | 250 | 300 / 589 |
| 20 | source of K/V and picks | 1 | 20 | 20 | keeps 2,048 candidate blocks | 181 | 199 | 388 / 640 |
| 21 | reader | 1 | 20 | 20 |  | 172 | 190 | 277 / 544 |
| 22 | reader | 1 | 20 | 20 |  | 172 | 198 | 273 / 539 |
| 23 | reader | 1 | 20 | 20 |  | 172 | 237 | 286 / 551 |
| 24 | source of picks | 1 | 20 | 24 | picks within 20's blocks | 178 | 184 | 365 / 629 |
| 25 | reader | 1 | 20 | 24 |  | 172 | 192 | 268 / 555 |
| 26 | reader | 1 | 20 | 24 |  | 172 | 197 | 276 / 557 |
| 27 | reader | 1 | 20 | 24 |  | 172 | 213 | 275 / 540 |
| 28 | source of picks | 1 | 20 | 28 | picks within 20's blocks | 178 | 182 | 368 / 656 |
| 29 | reader | 1 | 20 | 28 |  | 172 | 200 | 278 / 564 |
| 30 | reader | 1 | 20 | 28 |  | 172 | 187 | 274 / 540 |
| 31 | reader | 1 | 20 | 28 |  | 172 | 201 | 274 / 562 |
| 32 | source of picks | 1 | 20 | 32 | picks within 20's blocks | 178 | 173 | 367 / 642 |
| 33 | reader | 1 | 20 | 32 |  | 172 | 200 | 275 / 564 |
| 34 | reader | 1 | 20 | 32 |  | 172 | 199 | 279 / 561 |
| 35 | reader | 1 | 20 | 32 |  | 172 | 191 | 280 / 571 |
| 36 | source of picks | 1 | 20 | 36 | picks within 20's blocks | 178 | 193 | 394 / 667 |
| 37 | reader | 1 | 20 | 36 | its input feeds the drafter | 172 | 199 | 332 / 565 |
| 38 | reader | 1 | 20 | 36 | its input feeds the drafter | 172 | 211 | 338 / 587 |
| 39 | reader | 1 | 20 | 36 | its input feeds the drafter | 172 | 215 | 340 / 600 |

- **Three costs by kind (m, one row):** a reader takes 270 to 305 us, a source of picks about 90 more, an Engram layer 80 to 140 more. Layers 37 to 39 take 60 more, since the drafter wants their streams whole. From five rows on the experts level it out.
- The start file's residents cover 95 to 98% of the picks *it was made from* in every layer. On other text the share is far lower: 15 to 72% by layer in the lab's story with experts that stay (m).

### 1.4 What crosses, and how often

```mermaid
flowchart LR
  subgraph S1 [stage 1, layers 0-19, socket 0]
    c0[card 0] --- c1[card 1] --- c2[card 2] --- c3[card 3]
  end
  subgraph S2 [stage 2, layers 20-39, socket 1]
    c4[card 4 + drafter] --- c5[card 5] --- c6[card 6] --- c7[card 7]
  end
  S1 -- "92.5 KB a row, through RAM" --> S2
  S1 <-- "5.8 KB a row out, 41 KB back, a layer" --> CPU[CPU pool, both sockets]
  S2 <-- "the same" --> CPU
```

| What | From, to | Bytes a row | How often | Link |
|---|---|---:|---|---|
| a sublayer's parts, then the sum | card to card in a stage | 30.7 KB sent by each card (15.4 for the parts, 15.4 for the sums) | twice a layer, 80 a window | PCIe between cards, 7.2 to 10.0 GB/s by kernel stores (m) |
| a request | lead card to CPU | 5.8 KB (x as 8-bit) and a few bytes an expert | a layer with cold experts | PCIe, RAM |
| the answer | CPU to each card | 2 x 20.5 KB (one part a socket) | the same | RAM, PCIe |
| the state | stage 1 to stage 2 | 92,544: streams 81,920, `pre` 16, layer 20's blocks 8,192, picks 2,048, a compressed row 368 | once a window | RAM, across the sockets |
| stream means of 37-39 | last stage to the drafter | 61,440 | once a window | none, the drafter sits on that stage's first card |
| tokens and scores | head cards to host | 8 a card | once a window | PCIe |

From layer to layer *on* a card only the four streams, `pre`, `post`, `comb` and the shared picks go on. Cut at layer 20, the blocks, picks and compressed row in the hand-over are not used: the second stage makes them itself. They are 11% of it.

**The chain that can't be cut:** x of the experts contains attention's whole output, x of the next attention contains the experts' whole output. So each half layer needs its sum before the next begins. What the lag of `pre` does allow is to compute the mixing
numbers beside other work; #48 does that.

### 1.5 Engram

- Two tables of 384 million rows x 256 values. For each token 24 rows a table: hashes of the last 2, 3 and 4 tokens, eight of each, after case and accents are folded (99,092 ids left).
- They depend on the token numbers *alone*. They are known as soon as a token is drafted, a whole draft pass before layer 1 wants them.
- The 24 rows (6,144 values) go through one matrix (6,144 → 25,600, 167 MB) to four keys and a value. Each stream k gets X[k] += sigmoid(signed root of its match with key k) x value.
- The rows lie on disk behind the page cache, 210 bytes each (Q6_K).

### 1.6 The loop across tokens

```mermaid
sequenceDiagram
  participant H as Host
  participant A as Stage 1
  participant B as Stage 2
  participant D as Drafter (card 4)
  H->>A: last token + drafts, their Engram rows
  A->>B: streams after layer 19
  B->>D: stream means of layers 37-39 (seed)
  B->>H: best token of every row
  H->>H: keep drafts up to the first wrong one, one more token is free
  H->>D: draft from the new last token
  D->>H: 5 tokens and their chances
  H->>H: cut where the chance falls under 0.7
```

1. **Check.** The window holds the last sure token and up to five drafts. All its rows go through all 40 layers. Row i sees the rows before it in the window through the rings.
2. **Settle.** A draft stands if it is what the model itself chose (or passes the sampling test). The row behind the last one that stands gives a token for nothing.
3. **Commit.** Only the position moves. The K/V rows of wrong drafts stay in the ring and are written over; that is what the ring's other 128 places are for. Compressed rows of wrong drafts are written over in the same way.
4. **Draft.** DSpark: three small layers (window only, 128 experts, 3 a row) over the last sure token and four noise tokens, all five places at once. Then its head, and a chain of five steps: each adds a bias that depends on the token chosen before it.
   It reads the trunk only through the seed: one row a position and block, made from the inputs of layers 37 to 39.

**Computed again although it was known:** nothing for rows that stood. Rows of wrong drafts are thrown away whole (16% of the rows in thinking, 4% in answers, m). The head's and drafter's work on a row the planner cuts off is lost, too.
**Same for several rows of one window:** weights are read once for all rows of a launch, and an expert once for all rows that picked it. The index scores, picks and gathered rows are each row's own.

## Part 2: the bill

**Where the numbers come from.** Measured: a kernel trace of eight V100s, 785 windows of 1 to 12 rows with short contexts, experts that stay where they are, #48's eight settings. All sums over cards follow the *critical path*: between two places where the cards
meet, the slowest card counts. The least time is the larger of bytes / 825 GB/s (what the projections reach, m) and multiply-adds / 7.07 T/s (one a lane and clock); for sums bytes / 9 GB/s. The tracer's own delay at a window's start, 2.3 ms, is cut out.

### 2.1 A plain layer, by operation

First stage, a layer without index or Engram work, on the widest card (832 of 2,304 FF rows). Least / measured, us. At one and two rows the sum behind attention is part of the experts' boundary, and the shared expert runs beside the routed ones.

| Operation | MB read | 1 row | 2 | 4 | 8 | Gap at 1 / 4 / 8 rows, % of the layer |
|---|---:|---:|---:|---:|---:|---:|
| boundary before attention | 2.1 | 3 / 16 | 3 / 18 | 3 / 18 | 4 / 21 | 5 / 3 / 3 |
| q down, K/V | 9.7 | 12 / 23 | 12 / 23 | 12 / 36 | 12 / 29 | 4 / 5 / 3 |
| norms, the row stored | 0.0 | 0 / 11 | 0 / 11 | 0 / 11 | 0 / 11 | 4 / 2 / 2 |
| q up (16 heads) | 11.1 | 14 / 20 | 14 / 25 | 14 / 25 | 14 / 26 | 2 / 2 / 2 |
| attention | 0.2 | 1 / 34 | 3 / 34 | 6 / 35 | 12 / 36 | 11 / 6 / 4 |
| output down | 8.9 | 11 / 21 | 11 / 23 | 11 / 35 | 11 / 27 | 4 / 5 / 3 |
| output up | 11.1 | 14 / 22 | 14 / 24 | 14 / 30 | 14 / 29 | 3 / 3 / 2 |
| sum behind attention | 0.0 | in the boundary | in the boundary | 14 / 23 | 27 / 42 | - / 2 / 2 |
| boundary before the experts, router | 6.1 | 7 / 54 | 8 / 62 | 8 / 52 | 9 / 62 | 16 / 9 / 8 |
| routed experts | 6.8 an expert | 24 / 61 | 46 / 81 | 138 / 175 | 219 / 276 | 13 / 7 / 9 |
| shared expert (waited for), combine | 13.6 | 16 / beside | 16 / beside | 16 / 23 | 16 / 29 | - / 1 / 2 |
| sum behind the experts | 0.0 | 3 / 24 | 7 / 24 | 14 / 29 | 27 / 44 | 7 / 3 / 3 |
| **together** | | **108 / 286** | **139 / 324** | **249 / 492** | **364 / 630** | 62 / 49 / 42 |

- **Multiply-adds a row on this card, millions (d):** boundaries and router 3, query down with K/V 9, query up 10.5, attention 10.5, output down 8.4, output up 10.5, shared expert 12.8, each routed expert 12.8. Only for attention, from about
  one row on, do they outweigh the bytes.
- **At one row 62% of a layer is neither arithmetic nor memory, at eight rows 42%.** What remains is launches (about 19 a layer, 1.0 us between two, m), code fetched again, waits between cards, and blocks waiting for each other.
- **The largest gaps at one row:** the experts' boundary with the router (47 us), routed experts (37), attention (33), the experts' sum (20).
- **Attention takes 34 us whatever the rows up to 8,** and its arithmetic 1 to 12. It is a matter of latency, not of work.
- **From four rows on the routed experts lead,** and they run at 79% of what memory allows.
- **#70's six settings are not in this table.** Without a tracer they take another 2 to 4% off a window (m, #70). The trace also has runs of an older lab build with more settings, but five of those were dropped later. Where a number below comes from that build, it says so.

### 2.2 A whole window

ms, critical path over both stages, 40 layers:

| | 1 row | 2 | 3-4 | 5-6 | 7-12 |
|---|---:|---:|---:|---:|---:|
| projections | 3.4 | 3.7 | 4.0 | 4.0 | 4.7 |
| attention, norms, small kernels | 2.0 | 2.0 | 2.0 | 2.1 | 2.4 |
| index | 0.6 | 0.6 | 0.6 | 0.7 | 0.7 |
| boundaries, router, Engram's gate | 2.9 | 3.2 | 2.6 | 3.0 | 3.5 |
| sums between cards | 0.8 | 0.8 | 1.7 | 2.6 | 3.8 |
| routed experts | 2.5 | 3.4 | 5.9 | 9.8 | 13.7 |
| waiting for the shared expert, combine, record | 0.3 | 0.3 | 1.1 | 1.3 | 1.5 |
| **waiting for the CPU** | 10.8 | 18.5 | 11.5 | 4.4 | 5.3 |
| **both stages** | **23.2** | **32.5** | **29.5** | **27.8** | **35.6** |
| from layer 39 to the results | 0.49 | 0.51 | 0.48 | 0.60 | 0.66 |
| draft pass, one stream / two | 4.6 / 7.3 | | | | |

- **The CPU's part says more about the text than about the rows:** the narrow windows here are mostly a story with 40% of its picks on the cards, the wide ones code with 90% (m). In agents' work the stages wait for the CPU about a fifth of their time (m, earlier study).
- **A cold expert costs the CPU 150 us,** nearly in a straight line: 120 us for one a layer, 300 for three, 566 for five, 1,016 for eight (m, 201,000 calls). That is its 18.8 MB at the RAM's 125 to 130 GB/s. The cards' own work behind the request hides about 110 us of it at one row (d).
- **The answer's way back:** from the CPU's last expert until the last card has added the answer 34 us pass at three rows, 46 at six and 57 at ten (m, medians, 1,481 layers): in code about 21 us and 4 more a row. Only rows with a CPU expert cross the bus; each of those costs about 6.6 us.
- **Not in this trace: long contexts.** There the index grows: sharing its scores and picks between the cards alone brought 2.0 ms a window at 128,000 tokens (m, six cards, #48).
- **Starting a window** takes the host 0.54 ms at 1.4 rows and 0.98 at 6.9: Engram rows, embeddings and the graph's launch (m, without the tracer).
- **From stage to stage** 0.17 to 0.27 ms pass between the end of the send and the rows' arrival, whatever their number (m). The traced build still had 64 blocks waiting for the flag. Main has one (4d996bd), which should take about 0.12 ms off.
- **The drafter holds up the results.** Its seed runs before the head on the same card, so that card's results come 0.19 to 0.36 ms after the others' (m; 0.20 to 0.26 in the older lab build, whose draft kernels are faster).

### 2.3 The draft pass

One stream, five rows, us (m):

| | Before #66 | Older lab build, #66 and more | Least by bytes |
|---|---:|---:|---:|
| head, 129,280 rows | 1,276 | 886 | 852 |
| chain, five steps over 129,280 rows | 674 | 445 | 401 |
| routed experts | 741 | 658 | |
| other matrices | 904 | 728 | |
| shared expert | 272 | 212 | |
| attention, boundaries, router, norms | 735 | 541 | |
| **the pass** | **4,602** | **3,470** | |

Head and chain are now at the memory's limit. Only fewer bytes make them faster.
**The middle column is not what is served.** 186 us of its gain are the drafter's attention on the tensor cores, which is no longer part of #66: without that the pass takes about 3.66 ms (d). The experts' gains there come from other settings of that build, some of them dropped. #66 by itself takes 0.7 to 0.8 ms off a draft with one stream (m, #66).

### 2.4 A prompt chunk

4,038 rows through 21 layers on the first stage of *six* cards, mean of 139 chunks (m). For eight cards there is no such breakdown; there a chunk takes 1.51 s (m).

| | ms | Least, ms (d) |
|---|---:|---:|
| cold experts copied to the cards, 47 a layer, and computed there | 567 | links: 0.78 ms an expert |
| sums and shares of rows between cards | 430 | 240 to 290 |
| attention with its projections | 282 | 75 at the tensor cores' peak |
| waiting for the CPU's experts, 141 a layer | 223 | |
| experts in VRAM | 217 | 80 to 115 |
| index | 73 | |
| streams, Engram, shared expert, rest | 117 | |
| **together** | **1,909** | |

Two fifths of the time go into experts that aren't on the cards, and the same ones are fetched again for the next chunk.
That holds for the six cards of this table. On eight cards the first stage computes about 76% of a long read and waits 18 to 20% (m).

## Part 3: what follows

**How gains are counted.** Finished turns an hour at equal work with two or three agents. One ms less in the row check, draft, host of the second stage has been worth 2 to 3% in the replay (0.9 ms off the draft: +2.0, +2.8 and +2.9% for 2, 3 and 4 agents). The gains don't add up fully.
None of the items changes what the model computes, but two of them, 2 and 3, add in another order.

| # | What | Less a window | Turns an hour | Output | Effort | Risk |
|---:|---|---|---|---|---|---|
| 1 | The drafter scores a short word list | 1.0 ms (d) | **+2 to 3%** (d) | text identical | 2 to 3 days (g) | low |
| 2 | Boundaries shared by the cards from three rows on, with two trips less | up to 1.2 to 1.8 ms (g) | +0 to 4% (g) | same model, other rounding | 1 to 2 weeks (g) | high: the first form lost |
| 3 | The shared expert goes to the narrow cards | 0.2 to 0.4 ms (d) | +0.5 to 1% (d) | same model, other rounding | 3 to 5 days (g) | medium |
| 4 | Three launches a layer less | 0.3 to 0.4 ms (d) | +0.7 to 1% (d) | bit-identical | 3 to 4 days (g) | low |
| 5 | The seed goes behind the head | 0.20 to 0.26 ms (m, as delay, older lab build) | about +0.5% (d) | bit-identical | 1 day (g) | low |
| 6 | Shared boundaries in layers 37-39 and at the Engram layers | 0.2 to 0.4 ms, windows of 1 or 2 rows only (d) | +0.2 to 0.5% (d) | bit-identical | 3 days (g) | low |
| 7 | Long prompts: six upload buffers and not three | nothing in a window | about 0; a first read of 111,553 tokens 43.6 → 40.3 s (m) | bit-identical | built, #73 | **passed on the cards** |

### 1. The drafter scores a short word list

- **Why this model:** the drafter shares the trunk's head, 129,280 words, and its chain walks the same list five times. But in 1.76 million tokens of its own replies DeepSeek used only 15,660 different ones (m).
- **What a list misses (m),** built on two thirds of 225 coding exercises, tested on the rest; the conversation's own tokens added:

| List | Thinking | Answers | A programming language never seen: thinking, answers |
|---:|---:|---:|---:|
| 16,384 | 0.35% | 0.08% | 0.47%, 0.24% |
| 24,576 | 0.28% | 0.06% | 0.39%, 0.18% |
| 32,768 | 0.23% | 0.06% | 0.33%, 0.15% |

  Without the conversation's tokens 1.2 to 2.4% are missed. The first N numbers of the vocabulary are no substitute: 32,768 of them miss 10%.
- **Mechanism:** the head and the chain read rows through a list of row numbers; no weight is copied. The host adds a conversation's tokens to it. `dspark_head`, `k_ds_markov` / `k_draft_step`, `k_ds_pick`.
- **Gain:** at 24,576 rows the head falls from 886 to about 180 us and the chain from 445 to about 125 (d, by bytes).
- **Text:** a draft only proposes, the trunk decides. Greedy text stays the same with experts that stay; sampled text keeps its distribution. With experts that move, other windows move other experts,
  and rounding can tip a near tie, as it can today.
- **Kill test:** the drafter's own test on one card with a list of 24,576, five minutes: stop if a pass takes more than 2.8 ms. Then replies in German and prose, which the count above doesn't have: stop over 1%.

### 2. Boundaries shared from three rows on

- **Today** two boundaries, two sums and the router take 148 us a layer at four rows and 167 at six. #48's shared form takes 157 and 195, so it is used up to two rows only (m).
- **The bytes don't explain that:** at 9 GB/s four rows need 22 to 29 us. The rest is trips between cards that wait for each other: seven a layer in the shared form.
- **What the model allows:** the norm before each sublayer is one number a row. A card can send its columns *before* it knows that number, with its share of the squares in the same message, and the receiver scales afterwards. For attention's 8-bit input only the
  scale changes, not the codes. Two trips of seven go. If each card also sends one partial sum for the mixing numbers and not twenty, 12 of 65 KB a row go, too.
- **Kill test:** the shared boundary's test on four cards in that form, 2 days of work and 5 minutes of cards: stop unless it is under 120 us at four rows and 140 at six.

### 3. The shared expert goes to the narrow cards

- It is cut like the routed experts, by memory. So the wide cards have most of both, and end last: with #48 alone the shared expert is behind the routed ones by 17 us a layer at 3-4 rows, 20 at 5-6 and 24 from 7 on (m). In the older lab build it was 10, 15 and 18 to 20 (m). #70 makes the shared expert faster, so I expect less than #48's figures there (g); its own set has not been traced.
  The narrow cards are through 70 to 200 us earlier from three rows on.
- It counts only in layers where the CPU isn't later. I assume half of them for agents (g).
- **Kill test:** a trace of agents' windows: stop if the cards end last in fewer than a third of the layers.

### 4. Three launches a layer less

- The rounding between the two output projections (3.8 us and a gap) belongs into the end of the first one. The routes' bookkeeping (3.9 and a gap, first stage's lead card) can run beside the experts. Attention's last kernel (7.6 and a gap) can be its tiles' last block, as the kernels'
  author has noted.
- **Kill test:** one lab arm: stop under 0.2 ms a window.

### 5. The seed goes behind the head

- `ds41_layers` seeds before `head_collapse`. On the card that has both, the head waits for it. Behind the head the seed runs while the host settles the window; the draft pass waits for it as it does now.
- The seed has to leave the window's graph, or the results have to be copied inside it.
- **Kill test:** swap the two calls and compare the time to the results, one load: stop if the host waits for the seed instead.

### 6. Shared boundaries where the streams are wanted whole

- Layers 37 to 39 take 60 us more than their neighbours, since the drafter wants the mean of the streams there, and the layers around Engram 20 to 100 more. A mean can be taken by columns, each card its own, and collected once behind layer 39.
- **Kill test:** switch the drafter's taps off in the lab: the three layers have to come down to their neighbours' time.

### 7. Long prompts

*Corrected on 2026-12-24 with the prompt reader's own replay, and measured on the cards the same day. The first version applied six cards' shares to eight and promised 33 to 40 s.*

- **The brake is three buffers for experts on their way to a card** (`RAW` in `src/ds41_bulk.cu`, four experts each). A layer of a 4,000-token chunk copies about 29 experts. From the fourth group on a copy waits until the card has computed its resident
  experts. Six buffers make a long read 8 to 10% shorter (r), with the same launches in the same order and no more card memory. Then the CPU is the next limit: were it a fifth slower than assumed, 3 to 7% would be left (r).
- **How good the replay is:** 1.45 s a chunk on eight cards against 1.52 measured. On six cards it gives the measured effect of longer chunks exactly, 17.8% less time a row from 1,940 to 3,396 rows.
- **Kill test, passed:** the 111,553-token first read of the agent benchmark, alone, in 41.4 s or less, with the same replies. With three buffers it took 43.5 to 43.8 s (m, five runs). Measured with six by the prompt reader's author (#73), one run each way:

  | | Three buffers | Six | |
  |---|---:|---:|---:|
  | first conversation, 111,553 tokens read | 43.62 s | 40.28 s | -7.7% |
  | second conversation, 112,513 tokens read | 43.08 s | 38.92 s | -9.7% |
  | first word at the client, first / second | 54.6 / 44.8 s | 50.9 / 40.6 s | |
  | the writers' longest pause | 0.58 s | 0.55 s | |

  Both replies are the same word for word, and no expert lost its place on the cards. The replay was slightly too kind. Reads under about 2,000 tokens gain nothing.
- **Several chunks a layer:** up to layer 20 a chunk needs from the one before it only what that left in the same layer. So several can go through a layer one after another, and an expert copied for the first is still there for the last. Four at a time bring 8 to 10%
  with three buffers and about 17% with twelve (r), some 8 points more than six buffers alone. That takes about 0.7 GB more on each card (d) and 1 to 2 weeks (g).
- **`FNX_DS41_BULK_ROWS=8192` isn't worth a test:** 4 to 5% (r), for 470 MiB a card taken from the resident experts (d).

### Looked at, and out

| Idea | Why not |
|---|---|
| One sum a layer and not two, or a late one | each half layer reads the whole result of the one before; anything else is another model |
| Attention or the index dealt to the cards by layer kind | before the request for the CPU all cards have the same work and no room to take more |
| Another order of layers, or stages by kind | layers are a chain; the cut at 20 already hands over the least, and moving it is worth under 2% (r) |
| Room for experts by layer heat | no layer stands out: the five dearest hold 16 to 18% of the cold picks (r); the start file already ranks over all layers |
| Naming cold experts from the token or an earlier layer | right in 22% of cases at layers 2-19 and 12% above (m); RAM is what is short |
| The router's picks before the sum, from attention's low-rank output | possible, some 70 us earlier; but all hints right bring 1 to 3% (r) |
| Reusing rows over tokens | no row that stood is computed twice |
| Keeping a conversation's Engram rows | half of the look-ups repeat (m); the rows' time is only part of the 0.5 to 1 ms at a window's start |

**Still open, not mine:** asking for a drafted token's Engram rows while the drafter runs is known and unbuilt. The rows are known a whole draft pass before they are needed; earlier estimate 0.2 to 0.6 ms on new text.

**Notes only, since they change the model:** sums in fp16, picks kept for several rows or windows, fewer Sinkhorn rounds, experts left out when cold.

### Order

5 and 1 first: a day and three days, no risk for the text. 7 is built and has passed (#73). Then 4 and 6. 3 needs a trace of agents' windows. 2 is the largest and the least certain; its test comes before any building.

## Part 4: how it behaves on real text

m = measured on recorded picks, r = replayed by the engine's own placement rule, d = derived. 2026-12-24. This chapter is a study of its own and still grows: the hyper-connections, the index picks and the sink are not recorded yet.
Per-row figures come from the reads of two agent conversations of our own, 133,000 tokens each, about the same repository. **Layers 20 to 38 rest on the last 1,500 to 6,000 rows of each read only (one stretch of text), so their skew and
likeness are too high and must not be compared with layers 0 to 19. Layer 39 was never recorded by row.**

### 2 · Experts

| layers | picks in the hottest 64 / 128 of 384 (m) | of a row's six, also in the row before / 64 rows before (m) | distinct experts of 2 / 4 / 6 rows (m) |
|---|---|---|---|
| 0 | 38 / 62% | 0.4 / 0.3 | 11.6 / 22.0 / 31.5 |
| 1-5 | 52 / 75% | 1.6 / 0.7 | 10.5 / 18.4 / 25.4 |
| 6-14 | 59 / 82% | 1.7 / 0.8 | 10.4 / 17.5 / 23.5 |
| 15 | 51 / 72% | 1.0 / 0.5 | 11.0 / 19.5 / 26.9 |
| 16-19 | 62 / 83% | 1.3 / 0.7 | 10.8 / 18.8 / 25.6 |

- **Rows of one window share little.** Six rows ask for 23 to 32 experts a layer instead of 36, so a further row still brings three to five new ones. Consecutive windows share 34 to 38% of theirs (m).
- **The token foretells the early layers.** Six guesses hit 3.4 of 6 at layer 0, 2.7 at layers 1 to 5, 3.0 at layer 15 (right behind the second Engram table), 2.1 at layers 6 to 14; with the token before it 3.8, 3.2, 3.2, 2.4 (m,
  trained on one conversation, scored on the other; 64% of the token pairs occur in both, which flatters the pair).
- **An earlier layer foretells about as well**, and little is lost with distance: 24 names hold 4.0 of 6 from the layer before, 3.5 to 3.9 from six layers before (m).
- **But what matters are the cold ones, and there most names are wrong.** With token and layer l-2 together, one name a row and layer finds 26% of the cold picks of layers 2 to 19 and is right 22% of the time (3.5 wrong reads
  for a right one); in layers 20 to 38 24% and 12% (7 wrong ones). Eight cards at 20+20, today's start file, no moves (r). A name was always given; naming only when sure is not tested.
- **No layer stands out as the source of cold experts** (r, eight cards, 20+20, own2 start): 25 a window for two streams that think, 34 for code and for prose, 22 for an agent's replies. The five dearest layers hold 16 to 18%, 27% for agents
  (5, 7 to 10). Cheapest are layers 0, 19 and 39. The texts were among own2's sources, so these counts are on the low side.

**For the engine:** reading cold experts ahead by token or earlier layer costs 3.5 to 7 useless reads from RAM for each useful one, and RAM is what is short: not worth building as it stands (exact, but no gain).

### 5 · Drafter (Polyglot, temperature 1.0; m)

| | tokens a window | drafted | kept | kept at place 1 / 2 / 3 / 4 / 5 | rows thrown away |
|---|---|---|---|---|---|
| thinking (469,635 windows) | 2.43 | 1.90 | 76% | 78 / 86 / 90 / 92 / 93% | 16% |
| answers (26,379) | 5.29 | 4.49 | 95% | 98 / 98 / 98 / 98 / 97% | 4% |

- In thinking the first place is the weak one; a quarter of the windows offers nothing. It gets easier along the reply: 2.18 tokens a window in the first 250 tokens, 2.50 after 4,000. Languages lie between 2.37 and 2.56.
- **For the engine:** thrown-away rows cost a thinking stream about 1.0 ms a window without their cold experts (d: 0.46 rows at the 2.2 ms of the row-price study).
- Not recorded: prose, and which of the three taps matters.

### 6 · Engram (m, by token ids; the table merges some ids, so real repeats are at least these)

- Of the 24 rows a token looks up in each table, 48 to 50% were looked up before in the same conversation: 68 to 69% of the pairs, 45 to 47% of the threes, 32 to 35% of the fours. In the last 10,000 tokens 58 to 60%. Within the last 1,000 tokens 31 to 33%.
- All 48 rows depend on the last four token ids alone, so they are known as soon as a token is drafted, a whole draft pass before layer 1 wants them, and layer 14's thirteen layers earlier still.
- **For the engine:** a cache of a conversation's own rows would save at most half of the look-ups (exact). What a look-up costs in decode was not measured here.

### 1, 3, 4 · Attention, streams, convergence

No recording has them yet. A recorder in the CPU reference is planned.
