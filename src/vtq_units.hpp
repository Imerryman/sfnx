// DeepSeek V4.1 VTQ T2.5: canonical blocks, expert slices, and the integer terms of a dot product.
// The format constants come from CUDAXceed fddef87, src/quant/vtq.h (see NOTICE).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "xs_units.hpp"

namespace fnx::vtq {

constexpr uint32_t TYPE = 65;
constexpr int VALUES = 32, BLOCK = 128, FF_PER_BLOCK = BLOCK / VALUES, ROWS = 8;
constexpr size_t BLOCK_BYTES = 42, TILE_BYTES = ROWS * BLOCK_BYTES;

constexpr size_t ACT_BYTES = 72;  // one transformed activation unit and its original q8 scale
FNX_HD constexpr size_t act_bytes(int rows, int cols) { return size_t(rows) * (cols / VALUES) * ACT_BYTES; }

struct Slot {
    size_t up = 0, down = 0, bytes = 0;
};
FNX_HD constexpr size_t row_bytes(int cols) { return size_t(cols / BLOCK) * BLOCK_BYTES; }
FNX_HD constexpr size_t gu_unit(int cols) { return VALUES * row_bytes(cols); }
FNX_HD constexpr size_t dn_block(int rows) { return size_t(rows) * BLOCK_BYTES; }
FNX_HD constexpr int dn_first(int fb0) { return fb0 / FF_PER_BLOCK; }
FNX_HD constexpr int dn_count(int fb0, int fb1) {
    return fb0 < fb1 ? dn_first(fb1 - 1) - dn_first(fb0) + 1 : 0;
}
FNX_HD constexpr Slot slot(int fb0, int fb1, int cols, int rows) {
    const size_t up = size_t(fb1 - fb0) * gu_unit(cols);
    return {up, 2 * up, 2 * up + size_t(dn_count(fb0, fb1)) * dn_block(rows)};
}
FNX_HD constexpr size_t gu_tile(int band, int block, int cols) {
    return (size_t(band) * (cols / BLOCK) + block) * TILE_BYTES;
}
FNX_HD constexpr size_t dn_tile(int block, int band, int rows) {
    return size_t(block) * dn_block(rows) + size_t(band) * TILE_BYTES;
}

// Eight rows at one file block: 16 bytes of scales, four 64-byte planes of base words,
// then four 16-byte planes of high nibbles. Byte offsets within a plane are by row.
FNX_HD constexpr size_t base_offset(int q, int r) { return 16 + 64 * q + 8 * r; }
FNX_HD constexpr size_t high_offset(int q, int r) { return 272 + 16 * q + 2 * r; }
FNX_HD uint16_t read16(const uint8_t* p) { return uint16_t(p[0] | (unsigned(p[1]) << 8)); }
FNX_HD uint16_t scale_bits(const uint8_t* tile, int r) { return read16(tile + 2 * r); }

inline void pack_tile(const uint8_t* rows, size_t stride, uint8_t* tile) {
    for (int r = 0; r < ROWS; ++r) {
        const uint8_t* src = rows + size_t(r) * stride;
        std::memcpy(tile + 2 * r, src, 2);
        for (int q = 0; q < FF_PER_BLOCK; ++q) {
            std::memcpy(tile + base_offset(q, r), src + 2 + 8 * q, 8);
            std::memcpy(tile + high_offset(q, r), src + 34 + 2 * q, 2);
        }
    }
}
inline void take_tile(const uint8_t* tile, uint8_t* rows, size_t stride) {
    for (int r = 0; r < ROWS; ++r) {
        uint8_t* dst = rows + size_t(r) * stride;
        std::memcpy(dst, tile + 2 * r, 2);
        for (int q = 0; q < FF_PER_BLOCK; ++q) {
            std::memcpy(dst + 2 + 8 * q, tile + base_offset(q, r), 8);
            std::memcpy(dst + 34 + 2 * q, tile + high_offset(q, r), 2);
        }
    }
}
// Gate or up: 32 source rows, with all their columns, in four eight-row bands.
inline void pack_gu(const uint8_t* src, int cols, uint8_t* dst) {
    for (int band = 0; band < VALUES / ROWS; ++band)
        for (int b = 0; b < cols / BLOCK; ++b)
            pack_tile(src + size_t(band * ROWS) * row_bytes(cols) + size_t(b) * BLOCK_BYTES,
                      row_bytes(cols), dst + gu_tile(band, b, cols));
}
inline void take_gu(uint8_t* dst, int cols, const uint8_t* src) {
    for (int band = 0; band < VALUES / ROWS; ++band)
        for (int b = 0; b < cols / BLOCK; ++b)
            take_tile(src + gu_tile(band, b, cols),
                      dst + size_t(band * ROWS) * row_bytes(cols) + size_t(b) * BLOCK_BYTES, row_bytes(cols));
}
// Down: a whole disk block across all output rows. b is the global 128-column block.
inline void pack_dn(const uint8_t* src, int rows, int ff, int b, uint8_t* dst) {
    for (int r = 0; r < rows; r += ROWS)
        pack_tile(src + size_t(r) * row_bytes(ff) + size_t(b) * BLOCK_BYTES,
                  row_bytes(ff), dst + dn_tile(0, r / ROWS, rows));
}
inline void take_dn(uint8_t* dst, int rows, int ff, int b, const uint8_t* src) {
    for (int r = 0; r < rows; r += ROWS)
        take_tile(src + dn_tile(0, r / ROWS, rows),
                  dst + size_t(r) * row_bytes(ff) + size_t(b) * BLOCK_BYTES, row_bytes(ff));
}

// The bank is determined by the preceding step's state and this step's low bit.
// Each table word is four biased lattice integers, starting with the low byte.
FNX_HD constexpr int code(int bank, int index, bool wide) {
    constexpr uint32_t narrow[8] = {0xA4876C46u, 0xBA94795Cu, 0xA987693Fu, 0xC1977957u,
                                    0xAE886637u, 0xC99A7852u, 0xB389632Fu, 0xD19D774Du};
    constexpr uint32_t broad[8][2] = {
        {0x75665335u, 0xB9A39284u}, {0x7C6E5D47u, 0xCBAD9A8Bu},
        {0x74634E2Du, 0xC0A79484u}, {0x7C6C5940u, 0xD3B29D8Cu},
        {0x73604924u, 0xC6AB9784u}, {0x7C69553Au, 0xDCB7A08Du},
        {0x715C431Au, 0xCEAF9985u}, {0x7B675132u, 0xE6BDA48Fu},
    };
    const uint32_t word = wide ? broad[bank][index / 4] : narrow[bank];
    return int((word >> (8 * (index % 4))) & 255u) - 128;
}

// Decode one eight-value codeword and return the next trellis state.
FNX_HD int decode_codeword(unsigned word, unsigned high, int state, int16_t* out) {
    const int bank = 2 * state + int(word & 1);
    unsigned parity = 0;
    for (int i = 0; i < 7; ++i) {
        unsigned index = (word >> (1 + 2 * i)) & 3;
        if (i < 4) index |= ((high >> i) & 1u) << 2;
        parity ^= index;
        out[i] = int16_t(code(bank, int(index), i < 4));
    }
    out[7] = int16_t(code(bank, int((word >> 14 & 2u) | (parity & 1)), false));
    return int((word >> 1 & 1u) | (word >> 2 & 2u));
}

// A disk stream interleaves a 16-value segment from each rotated 64-value half.
// The trellis starts at state zero for each stream and crosses between the halves.
FNX_HD void decode_stream(const uint8_t* base, const uint8_t* high, int16_t* lo, int16_t* hi) {
    int state = 0;
    const unsigned bits = read16(high);
    for (int step = 0; step < 4; ++step) {
        int16_t* segment = step < 2 ? lo : hi;
        state = decode_codeword(read16(base + 2 * step), bits >> (4 * step), state, segment + 8 * (step % 2));
    }
}
FNX_HD void decode_rotated(const uint8_t* block, int16_t* values) {
    for (int q = 0; q < FF_PER_BLOCK; ++q)
        decode_stream(block + 2 + 8 * q, block + 34 + 2 * q, values + 16 * q, values + 64 + 16 * q);
}
FNX_HD void decode_rotated(const uint8_t* tile, int r, int16_t* values) {
    for (int q = 0; q < FF_PER_BLOCK; ++q)
        decode_stream(tile + base_offset(q, r), tile + high_offset(q, r), values + 16 * q, values + 64 + 16 * q);
}

FNX_HD constexpr uint32_t sign_word(int word) { return word == 0 ? 0xD4B26E19u : 0x71E8A34Du; }
FNX_HD constexpr bool negative(int col) { return (sign_word((col >> 5) & 1) >> (col & 31)) & 1u; }

// Inverse R64 = sign diagonal times Hadamard / 8. Do the integer transform first,
// so the original-coordinate weights have one exact shared factor, d / 16.
template <typename T>
FNX_HD void inverse_half(T* v) {
    for (int stride = 1; stride < 64; stride *= 2)
        for (int first = 0; first < 64; first += 2 * stride)
            for (int i = first; i < first + stride; ++i) {
                const T a = v[i], b = v[i + stride];
                v[i] = T(a + b);
                v[i + stride] = T(a - b);
            }
    for (int i = 0; i < 64; ++i)
        if (negative(i)) v[i] = -v[i];
}
FNX_HD void decode(const uint8_t* tile, int r, int16_t* values) {
    decode_rotated(tile, r, values);
    inverse_half(values);
    inverse_half(values + 64);
}
FNX_HD float unit_scale(uint16_t d) { return xs_h2f(d) * 0.0625f; }
FNX_HD void decode_block(const uint8_t* block, float* weights) {
    int16_t v[BLOCK];
    decode_rotated(block, v);
    const float d = xs_h2f(read16(block));
    for (int i = 0; i < BLOCK; ++i) weights[i] = (0.5f * float(v[i])) * d;
    inverse_half(weights);
    inverse_half(weights + 64);
    for (int i = 0; i < BLOCK; ++i) weights[i] *= 0.125f;
}
FNX_HD int sum(const int16_t* v, const int8_t* q) {
    int acc = 0;
    for (int i = 0; i < VALUES; ++i) acc += int(v[i]) * int(q[i]);
    return acc;
}

}  // namespace fnx::vtq
