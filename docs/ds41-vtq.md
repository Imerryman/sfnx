# DeepSeek V4.1 Flash VTQ T2.5

Selecting the official T2.5 GGUF selects VTQ for its routed experts. The
first target is the text core with drafts off. Engram input is handled
separately from the core's expert weights.

## File and expert slices

CUDAXceed `fddef87`, `src/quant/vtq.h` (`Traits`,
`decode_slice_canonical`, `decode_block_rot`) describes type 65. Each
128-column block contains a little-endian f16 scale, four streams of four
little-endian 16-bit base words, and a 16-bit word of four high nibbles for
each stream. A stream starts in state zero. Each base word determines the
next state and selects the current codebook bank with the previous state.
One codeword gives eight lattice values. The first two codewords in a stream
cover 16 consecutive values of the first rotated half, and the last two
cover 16 values of the second half. The last two depend on the first two
through the trellis state. The inverse transform spans all 64 values of each
half, so a 32-column cut needs weights outside the cut to decode.

The layout in [vtq_units.hpp](../src/vtq_units.hpp) is shared by RAM and
VRAM. For eight rows at a given disk block, a 336-byte tile holds 16 bytes
of scales, four 64-byte base planes and four 16-byte high planes. Rows are
consecutive inside a plane. The tile holds each original byte once and
`take_gu` and `take_dn` recover the file bytes. Canonical GGUF bytes stay
in the mapping.

- **Gate and up** are sliced by FF rows. Each 32-row unit is four bands
  of eight rows. All the column tiles for one band precede the next band.
- **Down** is sliced by FF columns. The slice holds all 128-column disk
  blocks intersecting the card's 32-column interval. Within a disk block
  the tiles run over the output rows in order. Only the FF blocks in
  `[fb0, fb1)` contribute to the dot product. A neighboring slice may keep
  a copy of the same boundary block. Each down block already includes its
  scales.
- **Slots** concatenate gate, up and down, with byte offsets and size from
  `vtq::slot`. Arena slots can be interleaved by unit as for i-quants.
  Moving a unit between RAM and VRAM is a byte copy.

For the eight-card stage with widths 832, 832, 320, 320 (each stage
covers 2,304 FF columns), the byte counts per expert are:

| FF columns | Gate bytes | Up bytes | Down blocks | Down bytes | Slot bytes |
| --- | ---: | ---: | --- | ---: | ---: |
| 0–831 | 1,397,760 | 1,397,760 | 0–6 | 1,505,280 | 4,300,800 |
| 832–1663 | 1,397,760 | 1,397,760 | 6–12 | 1,505,280 | 4,300,800 |
| 1664–1983 | 537,600 | 537,600 | 13–15 | 645,120 | 1,720,320 |
| 1984–2303 | 537,600 | 537,600 | 15–17 | 645,120 | 1,720,320 |

A whole expert is 11,612,160 bytes. Two repeated down blocks add 430,080
bytes over these four slices. For any card split,
`dn_first(fb0) = fb0 / 4` and `dn_count(fb0, fb1)` counts the inclusive
span of disk blocks ending at `(fb1 - 1) / 4`.

## Arithmetic

CUDAXceed's `dequant_block` applies two inverse R64 transforms
(Hadamard divided by eight, then a sign diagonal) to the lattice weights.
Its serving kernels use a different factorization.
`k_prequant_x_vtq_and_rot_f16` and `k_rot_f32_to_f16_qp` in
`src/ds41/ds41_kernels_vtq.cu` rotate the activations and either quantize
them to int8 with a scale per 128 or round them to f16 for HMMA.
Consequently, serving results also depend on its activation path.

sfnx keeps its original-coordinate q8 activations, including h, with a
scale per 32. The window computes and rounds h's q8 values using the f32
scale, then rounds the scale to fp16 for down. The CPU pool keeps the h
scale in f32. The predicted relative L2 from that rounding was `2.07e-4`,
and the measured relative L2 was `2.09e-4`. The inverse transform of
the signed lattice integers is an unnormalized integer Hadamard
followed by the sign diagonal. Its
coefficients fit in int16. A decoded weight is that coefficient times
`float(d) / 16`, including the codebook's factor of one half. For finite
f16 scales it is exactly the weight from CUDAXceed's host decoder.
Each row-unit contributes `float(sum) * ((float(d) / 16) * e)`, where
`sum` is the int32 dot of 32 coefficients with the existing int8 values
and `e` is their f32 scale. The conservative bound
`32 * 64 * 128 * 128 = 2^25` ignores cancellation. Cauchy–Schwarz and the
Hadamard norm give `|sum| <= sqrt(32) * 128 * 64 * 128 < 2^24`, so
conversion to float is exact. CPU and window use these terms. Accumulation
order across a row sets the final rounding.

### Where to transform

For one 64-value half, let `v` be the lattice weights and let `x0` and
`x1` be the two 32-value int8 units after applying their respective sign
bits. The two integer terms are exactly
`dot(v, [H32 x0, H32 x0])` and `dot(v, [H32 x1, -H32 x1])`.
This follows from the two-by-two block form of H64 and the symmetry of
H32. Each term keeps its own original f32 scale. A unit outside a down
slice has a zero contribution even when its partner is present. There is
zero error in the integer terms. With the same f32 accumulation order
and contraction the dot products are bit identical. CPU can keep
decoding in the original coordinates.

A warp reading a 336-byte tile has about 46 SM cycles of memory budget
at 800 GB/s across 80 SMs at 1.38 GHz. With eight weight rows per warp
and a lane per trellis stream, the weight transform alone needs 128
warp add/subtract instructions for the four stages within lanes and
64 add/subtract plus 64 shuffle instructions for the two stages between
lanes. Even at two warp instructions per SM cycle that is at least
128 cycles, before sign application and dot products. On activations,
four H32 units take 20 shuffles and 20 add/subtract operations, plus
sign selection, about 60 warp instructions before packing. A window
block shares the result across 64 weight rows, or eight tiles. At the
same issue rate that is about four cycles per tile for the transform
before packing. The transformed int16 values use two signed bytes with place values 1 and
256. A full tile then uses 32 DP4A instructions per activation row, eight
shuffles to sum the four streams' terms and four f32 FMAs. Those 44
instructions alone take at least 22 issue cycles. Integer reductions,
packing, the four trellis decode steps and loads add to this count. The
transform fits inside the bandwidth budget on activations, while the
whole product can still be issue-bound. The baseline timing is below.

Bulk reads take the existing original-coordinate fp16 inputs. The
weight tile uses H64, with `d * coefficient / 16` rounded once to fp16
before tensor-core multiplication with f32 accumulation. For finite,
representable weights the rounding contribution to absolute dot error
is bounded by `sum_i |x_i| * (2^-11 * |w_i| + 2^-25)`, relative to the
exact dot at those same fp16 inputs, before f32 accumulation error. This
keeps the bulk precision convention used for the other expert formats.
Inline and staged VTQ use the same unsplit WMMA accumulation over
successive groups of 16 columns. The product includes the same zero
padding on both sides of a cut down slice, so staging and launch packing
leave the output bits independent of how many rows visit an expert.

## Interfaces

| Part | Files and contract |
| --- | --- |
| Loader and moves | `gguf.*`, `ds41_model.*`, `numa_arena.*`, `ds41_adapt.*` and size/copy wiring in the engine, tier and bulk callers. |
| Window kernels | `experts_vtq`, the same jobs, buffers and `fb0` / `ffs` as `experts_iq`. The gate/up pointer is the start of the slot and the down pointer is `slot.down`. |
| Bulk kernels | `bulk::Experts` with `VTQ_ROWS` or `VTQ_COLS` and the same tiles whether resident or copied. `fb0` and the logical slice width bound the down product. |
| CPU pool | `cpu::LayerKinds::vtq()` identifies VTQ beside the existing `iq::Kind` values. Gate/up use the arena's 32-row units. Down uses whole VTQ blocks with the part's logical FF interval. The pool uses the same q8 h and dot terms. |
| Engram | The FP8 row reader and its metadata are a separate part. |

All three routed matrices of a VTQ layer must be T2.5. The loader and
callers select the VTQ path before any MXFP4 or i-quant dispatch.
Serving the text core requires an FP8 Engram safetensors index. Runtime
preflight refuses `--vision`, GGUF Engram donors and the
`deepseek_v41_dspark` sidecar.

The CPU contract checks reference fingerprints from CUDAXceed
`fddef87` in every build. The codeword fingerprint is FNV-1a 64 over
states 0–3 in order and all 20-bit codewords in ascending order. For each
step it hashes the eight biased lattice bytes in output order, followed
by the next state as one byte. The first official sample is hashed
separately in original column order as little-endian f32 bits, with zeros
normalized to positive zero.

To regenerate both fingerprints with the native reference, build the CPU
contract with `VTQ_REF` pointing to a directory containing CUDAXceed's
unmodified `src/quant/vtq.h` at that revision. With the CI VM wrapper,
stage the header at a path without spaces, pass `WITH=vtq.h=<path>`,
and set `VTQ_REF=/job/with` in the make arguments. Run
`bin/ds41_contract_test` there. It prints the two CUDAXceed fingerprints
and also compares all 64 official sample blocks directly.

## Cold experts

An early VTQ pool build on the server measured 0.465, 0.524, 0.673 and
0.963 ms per expert at 1, 2, 4 and 8 rows. The calls used four experts and
17 threads on each of two nodes. Bulk placement interpolates those points
and extends the last interval for larger jobs. The RAM read floor uses
the packed bytes in the pool at 133 GB/s. Reads still need a measurement
with full chunks.

Four equally sized pool parts keep two extra down blocks per expert,
430,080 bytes in total. The RAM budget includes these copies for cold
and RAM-backed resident experts.

## Official pack headers

The [core layout](../data/ds41-layout/official-VTQ-T2P5.txt),
[DSpark layout](../data/ds41-layout/official-VTQ-T2P5-dspark.txt) and
[shard extents](../data/ds41-layout/official-VTQ-T2P5-offsets.tsv) are
from the December 28 pack on the model host. The extents record each
file's size, aligned data start, and tensor count, followed by each
tensor's name and offset from the data start. The core has 1,044 tensors
in 12 shards. Its 120 routed tensors each hold 384 contiguous expert
matrices of 3,870,720 bytes. The core's names and omitted architecture
constants are handled for the checkpoint at revision
`8108c1f477ea07125394e8be834696f6f9b13cfe`.

| Core file type | Tensors | Loader path |
| --- | ---: | --- |
| F32 | 580 | Norms, routers, biases and stream mixes stay F32. Compressor projections follow the dense Q8_0 path. The Engram gate is the elementwise product of the separate F32 query and key scales. |
| Q8_0 | 331 | Dense projections and output head use the existing Q8_0 path. |
| F16 | 12 | Indexer key and weight projections use the existing dense Q8_0 path. |
| BF16 | 1 | The host reads token embedding rows directly as BF16 and expands them to F32. |
| VTQ_T2P5 | 120 | Routed experts use the layout above. |

The DSpark sidecar declares `deepseek_v41_dspark`, with nine T2.5
expert tensors. Its input projection and Markov output head are Q8_0,
the Markov embedding is F16, and the confidence projection and norms
are F32. The existing draft path expects MXFP4 routed experts and
BF16 Markov weights, so the loader refuses this sidecar by name.

The [sample bytes](../data/ds41-layout/official-VTQ-T2P5-samples.bin) are
eight consecutive 42-byte blocks from each of these file positions,
with expert 0 followed by expert 383 in each pair:

| Shard | Tensor | Byte offsets |
| --- | --- | --- |
| 1 | `blk.0.ffn_gate_exps.weight` | 2,216,374,368 and 3,698,860,128 |
| 1 | `blk.0.ffn_down_exps.weight` | 3,702,730,848 and 5,185,216,608 |
| 1 | `blk.0.ffn_up_exps.weight` | 5,189,087,328 and 6,671,573,088 |
| 11 | `blk.39.ffn_gate_exps.weight` | 13,929,149,600 and 15,411,635,360 |

The CPU loader plans the text core with drafts off. Serving it requires
the original FP8 Engram source and VTQ window, bulk and CPU pool kernels.

## Single-card check

Build `bin/ds41_vtq_test` with `ARCH=70 FNX_MODEL=ds41 FNX_NCARD=8`.
From the checkout root on a free V100, run:

```sh
timeout 9m bin/ds41_vtq_test
```

Every mode checks the shipped window and both bulk paths using the
checked-in sample and synthetic slots. `check` skips timings. The window
check covers gate, up, h and down, including 5, 7, 16, 32 and 64 rows
with multiple jobs for an expert. Bulk compares inline and staged outputs
bit for bit across row counts and launch splits, including 130 rows in
one launch versus 64 + 66. It also checks reordered expert groups,
resident and copied weights, and down slices crossing block boundaries.
The staged fp16 weights are compared bit for bit with the scalar decoder
and the products are compared with a double-precision reference at
relative L2 of at most `1e-5` per matrix.

### Window baseline and timing probes

On one 16 GB V100 at `dfad1887`, every correctness case in
`bin/ds41_vtq_test` passed. These are median microseconds over 20 graph
repetitions with synthetic resident slots and a 16 MiB L2 sweep before
each arm.

| FF start | Width | Rows | MXFP4 | IQ2/3 XXS | IQ3/3 XXS | VTQ T2.5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 832 | 1 | 84.0 | 45.1 | 56.3 | 109.6 |
| 0 | 832 | 2 | 130.0 | 78.8 | 100.4 | 200.7 |
| 0 | 832 | 4 | 225.3 | 132.1 | 155.6 | 358.4 |
| 0 | 832 | 8 | 405.5 | 224.3 | 270.3 | 624.6 |
| 1664 | 320 | 8 | 187.4 | 113.7 | 135.2 | 402.4 |

After `check` passes, use these shorter runs from the checkout root.

| Command | What it measures |
| --- | --- |
| `bin/ds41_vtq_test window win-fast` | One window arm. The arms are `mx`, `iq2`, `iq3`, the historical `vtq-old` and production `win-fast`. Omit the arm to compare all five. |
| `bin/ds41_vtq_test breakdown` | At widths 832 and 320, the fused gate/up/h, gate/up alone, h alone and down launches. For each matrix launch it also probes streaming loads, trellis decode from a resident codeword, integer dots from shared transformed units and the activation transform. |
| `bin/ds41_vtq_test fixed-breakdown` | The same probes with six active experts and constant grid capacity at every row count. This separates rising jobs and weight traffic from rising activation rows per expert. |
| `bin/ds41_vtq_test bulk` | Gate/up and down separately over eight resident experts at 1, 8, 32, 33, 48, 64, 96, 128 and 512 rows each. The arms are `mx`, `iq2`, `iq3`, `bulk-inline` and `bulk-decode4`. |
| `bin/ds41_vtq_test trial short-reads` | The bulk matrix table plus the full inline and `bulk-window` pipelines at 1, 2 and 4 rows per expert. The window timing includes input quantization and reports the output difference as relative L2. This arm stays in the benchmark because its rounding differs. |

The breakdown arms are `guh`, `gu`, `h`, `down`, and `gu-*` or `dn-*`
with `loads`, `decode`, `dots` or `transform`. Their times are diagnostic
because isolated instructions have different overlap, registers and
shared-memory traffic from the fused launch. The original window workload
increases both the number of activation rows and the number of distinct
experts. Its scaling alone leaves the per-row and per-expert costs
unresolved.

### Earlier window alternatives

A signed DP2A pairs two int16 activations with two int8 lattice values.
It takes two dot instructions per four values, as in the split-byte path,
and removes the two-plane reconstruction arithmetic.

An HMMA path can keep the integer terms exact with one fp16 value per
transformed coefficient and a correction. Every entry of one H32 result
has the parity `p` of its original int8 unit sum, since addition and
subtraction agree modulo two. Subtracting `p` gives even integers in
`[-4096, 4096]`, all exactly representable in fp16. For the lower unit
restore `p * sum(v)`. For the upper unit restore
`p * (sum(v[0:32]) - sum(v[32:64]))`. Apply the original q8 scale after
the correction. The absolute sum of products in the even-coefficient dot is bounded by
`(sqrt(2) * 4096 + 8) * 1024 < 2^23`, so fp32 has room for all integer
partial sums. The HMMA arm passed its card checks at `e29e6a9c` but lost the timings.

Rounding the H32 to fp16 directly can perturb an integer entry by at most
one. The pre-scale absolute error of a 32-column term is bounded by
`64 * 128 = 8192`, or `8192 * abs((d/16) * e)` after scaling, before
fp32 row accumulation. This alternative would need a separate timing and
quality check before a change to the arithmetic contract.

### Bulk and window trial

On the same V100 at `a84e1b9e`, with six fixed experts, gate/up/h at 832
columns took 64.5, 159.7 and 301.1 µs at 1, 4 and 8 rows. The isolated
transform took 18.4, 53.2 and 99.3 µs. Loads took 29.7, 52.2 and 98.3 µs
even with the expert set fixed, since the baseline rereads the weights
in passes of two. For bulk at 832 columns, eight experts and 128 rows
per expert, VTQ gate/up and down took 2,096 and 1,080 µs. MXFP4 took 401
and 188 µs.

The `e29e6a9c` trial checked each of these arms against the same scalar
references and timed them alongside the original kernels.

| Arm | Implementation and comparison |
| --- | --- |
| `bulk-decode1`, `bulk-decode4` | Decode each active expert once to fp16 global scratch and reuse the existing HMMA.884 tile product across its jobs. The one- and four-expert groups cost 16.25 and 65 MiB of weight scratch for gate/up at width 832, and half that for down. This measures the benefit of complete decode reuse against the cost of writing and reading the dense weights. |
| `bulk-wide64`, `bulk-wide128`, `bulk-wide256` | Decode in shared memory, with two weight rows per warp during the inverse Hadamard. The decoded tile serves up to 64, 128 or 256 tokens before another CTA has to decode it. These arms have no global weight scratch. The 64-row arm helps attribute gains from the new decoder separately from larger tiles. |
| `win-pre4`, `win-pre4s`, `win-pre8` | Transform x once in a small launch and h while each pick is quantized. Decode the weights once for a pass of up to four or eight rows. The `s` arm stages the already transformed rows through shared memory. This compares activation reads and occupancy at the same four-row pass size. |
| `win-dp2a` | Four-row passes with signed int16 transformed activations and signed int8 lattice coefficients. The paired DP2A operations replace split-byte DP4A and its accumulator reconstruction. |
| `win-hmma` | Pre-transform the activations to parity-adjusted fp16 and feed integer lattice values to Volta HMMA. The two units in each half have separate accumulators, then integer parity correction and original q8 scales. |

The window arms use 72 bytes of scratch per transformed 32-value unit.
At width 832 with eight input rows and 48 picks this is about 178 KiB per
card. The HMMA arm adds about 312 KiB for staged gate and up outputs. The
trial prints register counts, local and shared memory and the occupancy
estimate for the candidate kernels. The arms above describe the historical `e29e6a9c` trial.

### Measured paths in the engine

The V100 trial at `e29e6a9c` passed all candidate checks. At width 832,
the shared pretransformed window took 100, 305 and 567 µs at 1, 4 and 8
rows. The previous VTQ window took 114, 330 and 626 µs and MXFP4 took 88,
220 and 410 µs. This put shared pretransforms into the card's window arena. The newer decoder measurements are below.

Bulk groups up to four experts with enough rows and stages each matrix
once for the unsplit VTQ product. Gate/up uses staging from 128
rows per expert. Down uses it from 32 rows on slices up to 832 columns,
and from 128 rows on the wider unmeasured slices. Shorter runs keep the
in-CTA decoder with direct trellis state extraction. The width-832
gate/up scratch has 65 MiB of fp16 weights plus the compact job list,
carved into each bulk slot's expert phase.
The same workspace serves the resident and copied products, one at a
time on that slot's compute stream.

### Final window selection

On 2026-12-28, all arms at `9bd7f1ed` passed correctness on one 16 GB
V100. These are median microseconds over 20 graph repetitions with
synthetic resident experts and a 16 MiB L2 sweep before each arm.

| FF start | Width | Rows | MXFP4 | IQ3/3 XXS | Previous VTQ (`win-pre4s`) | VTQ (`win-fast`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 832 | 1 | 87.0 | 57.3 | 100.4 | 96.2 |
| 0 | 832 | 4 | 222.2 | 151.6 | 307.2 | 291.8 |
| 0 | 832 | 8 | 408.6 | 271.4 | 566.3 | 535.6 |
| 1664 | 320 | 1 | 54.3 | 35.8 | 60.4 | 57.3 |
| 1664 | 320 | 4 | 109.6 | 74.8 | 156.7 | 152.6 |
| 1664 | 320 | 8 | 192.5 | 137.2 | 275.5 | 265.2 |

Production uses `win-fast`, the shared pretransformed window with
direct trellis state extraction and packed selectors. It retains the
original integer terms and scratch size. At width 832, the isolated
gate/up decode probe went from 34.8 / 113.7 / 218.1 µs to
31.7 / 103.5 / 189.4 µs at 1 / 4 / 8 rows. Those savings are smaller
than the remaining gap to MXFP4. Each full tile still does 32 DP4A
instructions and eight stream-reduction shuffles per activation row.
With four rows resident in the pass, gate/up uses 104 registers per
thread and 47,200 bytes of shared memory, which allow two CTAs per SM.
The 64-register, four-CTA trial led at six rows of width 832. It also
led at widths 928 and 1152 for 2, 4, 6 and 8 rows. Its shorter passes
reread weights. More distinct jobs still mean
more distinct expert weights to read. At width 832 the measured fast
path needs about 24% less time at four and eight rows to match MXFP4.

The subsequent whole-model comparison against UD-Q2_K_XL used the same
build and settings. VTQ and UD-Q2_K_XL delivered 115.5 / 166.0, 127.2 /
167.3, 187.6 / 218.6 and 228.8 / 293.2 tokens per second at 1, 2, 4 and 6
lanes. For reads of 128, 512, 2,048 and 6,000 tokens, the corresponding
rates were 225 / 545, 542 / 1,183, 1,152 / 1,904 and 1,795 / 2,735.

### Bulk staging cost

At width 832 and 512 rows per expert, the 2026-12-28 trial measured
2,049.0 µs for staged gate/up with original-coordinate fp16 weights,
2,251.8 µs with rotated inputs and staged fp16 lattice weights, and
1,381.4 µs for MXFP4. Bulk keeps the original-coordinate staging and
its existing row cutoffs.

Eight width-832 gate/up slices have
`8 * 2 * 832 * 5120 = 68,157,440` weights. That is 22.4 MB of
packed input and 136.3 MB (130 MiB) of staged fp16 writes across two
four-expert groups. At the 800 GB/s rate used above, peak-rate streaming
would take about 28 µs to read the pack and 170 µs to write the weights.
A full readback from HBM would add another 170 µs. The observed staged
gate/up time of 722–733 µs at 1–32 rows includes the decode, the writes
and the short HMMA launch. It leaves the effective write rate and the
decoder's issue cost unresolved. The decoder launches 66,560 CTAs for
these slices and still has trellis, H64, conversion and scatter
instructions. Removing H64 while retaining the fp16 staging volume
did not improve the measured arm.

Time the decode launch separately from the product before changing the
bulk path. A candidate would stage the signed lattice bytes plus one
f16 scale per 128 values, about 69.2 MB for these eight slices, and
convert them inside the HMMA tile load with activations rotated once.
That would test the staged write and read volume against the added
tile conversion cost. It would also need its own rounding and output
comparison before replacing original-coordinate fp16 staging.
