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
float scale per 32. The inverse transform of the signed lattice integers
is an unnormalized integer Hadamard followed by the sign diagonal. Its
coefficients fit in int16. A decoded weight is that coefficient times
`float(d) / 16`, including the codebook's factor of one half. For finite
f16 scales it is exactly the weight from CUDAXceed's host decoder.
Each row-unit contributes `float(sum) * ((float(d) / 16) * e)`, where
`sum` is the int32 dot of 32 coefficients with the existing int8 values
and `e` is their f32 scale. The conservative bound
`32 * 64 * 128 * 128 = 2^25` ignores cancellation. Cauchy–Schwarz and the
Hadamard norm give `|sum| <= sqrt(32) * 128 * 64 * 128 < 2^24`, so
conversion to float is exact. CPU, window and bulk use these terms.
An implementation may transform activations in integer arithmetic if it
preserves each 32-column term, its scale and the slice limits. Accumulation
order across a row sets the final rounding.

## Interfaces

| Part | Files and contract |
| --- | --- |
| Loader and moves | `gguf.*`, `ds41_model.*`, `numa_arena.*`, `ds41_adapt.*` and size/copy wiring in the engine, tier and bulk callers. |
| Window kernels | `experts_vtq`, the same jobs, buffers and `fb0` / `ffs` as `experts_iq`. The gate/up pointer is the start of the slot and the down pointer is `slot.down`. |
| Bulk kernels | `bulk::Experts` with `VTQ_ROWS` or `VTQ_COLS` and the same tiles whether resident or copied. `fb0` and the logical slice width bound the down product. |
| CPU pool | `cpu::LayerKinds::vtq()` identifies VTQ beside the existing `iq::Kind` values. Gate/up use the arena's 32-row units. Down uses whole VTQ blocks with the part's logical FF interval. The pool uses the same q8 h and dot terms. |
| Engram | The FP8 row reader and its metadata are a separate part. |

All three routed matrices of a VTQ layer must be T2.5. The loader and
callers select the VTQ path before any MXFP4 or i-quant dispatch. Unsupported
VTQ paths fail by name while their kernels are being wired.

The CPU contract can use the original CUDAXceed decoder by setting
`VTQ_REF` to a directory containing its `vtq.h` at build time. In the
CI VM wrapper, pass the header as `WITH=vtq.h=<path>` and build with
`VTQ_REF=/job/with`. The test covers every 20-bit codeword across all
incoming states, scale edges, the original-coordinate dot and slice
round trips.
