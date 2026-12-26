// The i-quant expert matrices (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S; Unsloth's UD-Q2_K_XL of DeepSeek V4.1 Flash) as the engine keeps
// them: one layout, the same bytes in RAM for the CPU pool and in VRAM for the windows and the prompt path, so that an expert moves by
// plain copies. It is the file's own fields put elsewhere: nothing is rounded, and the file's bytes come back out of it (take_*).
//
// A block of the file holds 256 values of a row and one f16 d. Its eighths, 32 values each, decode by themselves given d; one is a
// ROW-UNIT here, and the row-units of eight rows in the same 32 columns lie together:
//   A   8 x 8 bytes, row r's at 8 r   (a 16-byte load has rows r and r + 1)
//         IQ2_XXS  4 grid indices of 8 bits; u32: 4 sign indices of 7 bits, the scale in bits 28..31
//         IQ2_XS   4 u16: the grid index in bits 0..8, the sign index in bits 9..15
//         IQ2_S    4 grid indices' low 8 bits; 4 bytes of 8 signs
//         IQ3_XXS  8 grid indices of 8 bits
//         IQ3_S    8 grid indices' low 8 bits
//   R   the rest of the eight, rest_bytes(kind) in all
//         IQ2_XS   row r's byte r: the scale of values 0..15 in its low half, of 16..31 in its high half
//         IQ2_S    row r's bytes 2 r: the grid indices' bits 8..9 (index i's in bits 2 i), and 2 r + 1: the scales as IQ2_XS's
//         IQ3_XXS  row r's u32 at 4 r: 4 sign indices of 7 bits, the scale in bits 28..31
//         IQ3_S    row r's u32 at 4 r: 32 signs; then its bytes 32 + 2 r: the grid indices' bit 8 (index i's in bit i), and 33 + 2 r: the scale
//   D   8 x 2 bytes, the eight rows' d: one D for the eight units of a 256-column block
// The matrices are cut by FF blocks of 32 values, as the MXFP4 ones are, and a cut part keeps whole UNITS:
//   gate, up   32 rows of all the columns: four bands of eight rows, each its A's, its R's and its D's one after another
//   down       32 columns of all the rows: every eight rows' A one after another, then their R's. Its d's are apart, a D-BLOCK for each
//              256 FF columns (every eight rows' D), as a part need not begin at one: FF blocks [b0, b1) read D-blocks b0 / 8 .. (b1 - 1) / 8
//
// The value j of a row-unit is grid value x sign x D x (2 s + 1), with D = d x step(kind), exact in f32 and bit for bit what ggml's
// dequantize_row_* gives. A row-unit against 32 int8 activations q of scale e is, on the CPU and on the cards alike,
//   float(sum) x (D x e), sum = the whole number of (2 s_j + 1) g_j q_j over its values (below 2^24: f32 holds it)
// so both have the same term for the same rows; they differ in the order in which a row's terms are added. llama.cpp's CUDA dot products
// divide that sum as a whole number first and lose its fraction (vecdotq's IQ2_*, IQ3_XXS).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "xs_units.hpp"   // FNX_HD, xs_h2f

namespace fnx::iq {

enum class Kind : uint8_t { MXFP4, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S };
constexpr int KINDS = 6;
constexpr int VALUES = 32, ROWS = 8, BLOCK = 256;   // of a row-unit; rows side by side; values of a file's block
constexpr size_t A_BYTES = 64, D_BYTES = 16;

// ggml's type numbers (gguf.hpp has the same; the CPU pool's programs do without it). False: none of these
constexpr bool kind_of(uint32_t type, Kind& k) {
    switch (type) {
        case 39: k = Kind::MXFP4; return true;
        case 16: k = Kind::IQ2_XXS; return true;
        case 17: k = Kind::IQ2_XS; return true;
        case 22: k = Kind::IQ2_S; return true;
        case 18: k = Kind::IQ3_XXS; return true;
        case 21: k = Kind::IQ3_S; return true;
        default: return false;
    }
}
constexpr const char* name(Kind k) {
    constexpr const char* n[KINDS] = {"MXFP4", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"};
    return n[int(k)];
}
FNX_HD constexpr bool grid8(Kind k) { return k == Kind::IQ2_XXS || k == Kind::IQ2_XS || k == Kind::IQ2_S; }   // 4 indices of 8 values, else 8 of 4
FNX_HD constexpr int block_bytes(Kind k) {   // of the file's block of 256 values
    return k == Kind::IQ2_XXS ? 66 : k == Kind::IQ2_XS ? 74 : k == Kind::IQ2_S ? 82 : k == Kind::IQ3_XXS ? 98 : k == Kind::IQ3_S ? 110 : 8 * 17;
}
FNX_HD constexpr int rest_bytes(Kind k) {
    return k == Kind::IQ2_XS ? 8 : k == Kind::IQ2_S ? 16 : k == Kind::IQ3_XXS ? 32 : k == Kind::IQ3_S ? 48 : 0;
}
FNX_HD constexpr float step(Kind k) { return grid8(k) ? 0.125f : k == Kind::IQ3_XXS ? 0.25f : 1.0f; }
constexpr int most(Kind k) { return grid8(k) ? 43 : k == Kind::IQ3_XXS ? 62 : k == Kind::IQ3_S ? 15 : 12; }   // the largest grid value

// ---- sizes. cols: gate and up's (whole blocks of 256), rows: down's (whole eights); MXFP4 as the GGUF counts, 17 bytes for 32 values
FNX_HD constexpr size_t band_bytes(Kind k, int cols) {   // eight rows of gate or up
    return k == Kind::MXFP4 ? size_t(cols) / 32 * 8 * 17 : size_t(cols) / 32 * (A_BYTES + rest_bytes(k)) + size_t(cols) / BLOCK * D_BYTES;
}
FNX_HD constexpr size_t gu_unit(Kind k, int cols) { return 4 * band_bytes(k, cols); }
FNX_HD constexpr size_t dn_unit(Kind k, int rows) { return k == Kind::MXFP4 ? size_t(rows) * 17 : size_t(rows) / 8 * (A_BYTES + rest_bytes(k)); }
FNX_HD constexpr size_t d_block(Kind k, int rows) { return k == Kind::MXFP4 ? 0 : size_t(rows) / 8 * D_BYTES; }
FNX_HD constexpr int d_first(int b0) { return b0 / 8; }
FNX_HD constexpr int d_count(int b0, int b1) { return b1 > b0 ? (b1 - 1) / 8 - b0 / 8 + 1 : 0; }

// An expert's slice [b0, b1) on a card: gate's units, up's, down's, then the D-blocks it reads
struct Slot {
    size_t up = 0, down = 0, d = 0, bytes = 0;   // where they begin; the whole
};
FNX_HD constexpr Slot slot(Kind gu, Kind dn, int b0, int b1, int cols, int rows) {
    const size_t n = size_t(b1 - b0);
    Slot s;
    s.up = n * gu_unit(gu, cols);
    s.down = 2 * s.up;
    s.d = s.down + n * dn_unit(dn, rows);
    s.bytes = s.d + size_t(d_count(b0, b1)) * d_block(dn, rows);
    return s;
}

// ---- the file's bytes to a row-unit's place and back, on the host. block: 256 values; c: its eighth; r: the row of the eight
inline void put(Kind k, const uint8_t* block, int c, int r, uint8_t* a, uint8_t* rest) {
    uint8_t* to = a + 8 * r;
    switch (k) {
        case Kind::IQ2_XXS: std::memcpy(to, block + 2 + 8 * c, 8); break;
        case Kind::IQ2_XS: std::memcpy(to, block + 2 + 8 * c, 8), rest[r] = block[66 + c]; break;
        case Kind::IQ2_S:
            std::memcpy(to, block + 2 + 4 * c, 4), std::memcpy(to + 4, block + 34 + 4 * c, 4);
            rest[2 * r] = block[66 + c], rest[2 * r + 1] = block[74 + c];
            break;
        case Kind::IQ3_XXS: std::memcpy(to, block + 2 + 8 * c, 8), std::memcpy(rest + 4 * r, block + 66 + 4 * c, 4); break;
        case Kind::IQ3_S:
            std::memcpy(to, block + 2 + 8 * c, 8), std::memcpy(rest + 4 * r, block + 74 + 4 * c, 4);
            rest[32 + 2 * r] = block[66 + c], rest[33 + 2 * r] = uint8_t(block[106 + c / 2] >> 4 * (c % 2) & 15);
            break;
        case Kind::MXFP4: break;
    }
}
inline void take(Kind k, uint8_t* block, int c, int r, const uint8_t* a, const uint8_t* rest) {   // (block's scales of IQ3_S: zero before)
    const uint8_t* from = a + 8 * r;
    switch (k) {
        case Kind::IQ2_XXS: std::memcpy(block + 2 + 8 * c, from, 8); break;
        case Kind::IQ2_XS: std::memcpy(block + 2 + 8 * c, from, 8), block[66 + c] = rest[r]; break;
        case Kind::IQ2_S:
            std::memcpy(block + 2 + 4 * c, from, 4), std::memcpy(block + 34 + 4 * c, from + 4, 4);
            block[66 + c] = rest[2 * r], block[74 + c] = rest[2 * r + 1];
            break;
        case Kind::IQ3_XXS: std::memcpy(block + 2 + 8 * c, from, 8), std::memcpy(block + 66 + 4 * c, rest + 4 * r, 4); break;
        case Kind::IQ3_S:
            std::memcpy(block + 2 + 8 * c, from, 8), std::memcpy(block + 74 + 4 * c, rest + 4 * r, 4);
            block[66 + c] = rest[32 + 2 * r], block[106 + c / 2] |= uint8_t(rest[33 + 2 * r] << 4 * (c % 2));
            break;
        case Kind::MXFP4: break;
    }
}
// 32 rows of gate or up, the first at `rows`, as they lie in the file, into a unit
inline void pack_gu(Kind k, const uint8_t* rows, int cols, uint8_t* unit) {
    const size_t row = size_t(cols) / BLOCK * block_bytes(k), a_all = size_t(cols) / 32 * A_BYTES, r_all = size_t(cols) / 32 * rest_bytes(k);
    for (int band = 0; band < 4; ++band, unit += band_bytes(k, cols))
        for (int r = 0; r < ROWS; ++r)
            for (int b = 0; b < cols / BLOCK; ++b) {
                const uint8_t* block = rows + (size_t(band) * ROWS + r) * row + size_t(b) * block_bytes(k);
                for (int c = 0; c < 8; ++c) put(k, block, c, r, unit + (size_t(b) * 8 + c) * A_BYTES, unit + a_all + (size_t(b) * 8 + c) * rest_bytes(k));
                std::memcpy(unit + a_all + r_all + size_t(b) * D_BYTES + 2 * r, block, 2);
            }
}
inline void take_gu(Kind k, uint8_t* rows, int cols, const uint8_t* unit) {
    const size_t row = size_t(cols) / BLOCK * block_bytes(k), a_all = size_t(cols) / 32 * A_BYTES, r_all = size_t(cols) / 32 * rest_bytes(k);
    std::memset(rows, 0, 32 * row);
    for (int band = 0; band < 4; ++band, unit += band_bytes(k, cols))
        for (int r = 0; r < ROWS; ++r)
            for (int b = 0; b < cols / BLOCK; ++b) {
                uint8_t* block = rows + (size_t(band) * ROWS + r) * row + size_t(b) * block_bytes(k);
                for (int c = 0; c < 8; ++c) take(k, block, c, r, unit + (size_t(b) * 8 + c) * A_BYTES, unit + a_all + (size_t(b) * 8 + c) * rest_bytes(k));
                std::memcpy(block, unit + a_all + r_all + size_t(b) * D_BYTES + 2 * r, 2);
            }
}
// FF block fb of down's rows [r0, r1) (eights; `down` the whole matrix, rows of ff values as in the file) into the unit of all its `rows` rows
inline void pack_dn(Kind k, const uint8_t* down, int rows, int ff, int fb, uint8_t* unit, int r0, int r1) {
    const size_t row = size_t(ff) / BLOCK * block_bytes(k), rest = size_t(rows) / 8 * A_BYTES;
    for (int n = r0; n < r1; ++n)
        put(k, down + size_t(n) * row + size_t(fb / 8) * block_bytes(k), fb % 8, n % 8, unit + size_t(n / 8) * A_BYTES, unit + rest + size_t(n / 8) * rest_bytes(k));
}
inline void pack_dn(Kind k, const uint8_t* down, int rows, int ff, int fb, uint8_t* unit) { pack_dn(k, down, rows, ff, fb, unit, 0, rows); }
inline void pack_d(Kind k, const uint8_t* down, int rows, int ff, int block, uint8_t* d) {
    const size_t row = size_t(ff) / BLOCK * block_bytes(k);
    for (int n = 0; n < rows; ++n) std::memcpy(d + 2 * size_t(n), down + size_t(n) * row + size_t(block) * block_bytes(k), 2);
}

// ---- what a row-unit says, on the host and on a card
struct Tabs {   // ggml-common.h's tables, the host's or the device's
    const uint64_t *iq2xxs = nullptr, *iq2xs = nullptr, *iq2s = nullptr;   // [256], [512], [1024]: 8 values
    const uint32_t *iq3xxs = nullptr, *iq3s = nullptr;                     // [256], [512]: 4 values
    const uint8_t* ksigns = nullptr;                                       // [128]: a sign index's 8 signs
};
struct Fields {
    uint16_t grid[8];    // the indices: 4 of 8 values, or 8 of 4
    uint8_t signs[4];    // of eight values each, bit j set: value j is negative
    uint8_t scale[2];    // s of values 0..15 and of 16..31
};
FNX_HD uint32_t load32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
// a, rest: the eight row-units' A and R
FNX_HD Fields fields(Kind k, const uint8_t* a, const uint8_t* rest, int r, const Tabs& t) {
    Fields f{};
    const uint8_t* p = a + 8 * r;
    if (k == Kind::IQ2_XXS || k == Kind::IQ3_XXS) {
        const uint32_t u = load32(k == Kind::IQ2_XXS ? p + 4 : rest + 4 * r);
        for (int i = 0; i < 4; ++i) f.signs[i] = t.ksigns[u >> 7 * i & 127];
        f.scale[0] = f.scale[1] = uint8_t(u >> 28);
    }
    switch (k) {
        case Kind::IQ2_XXS: for (int i = 0; i < 4; ++i) f.grid[i] = p[i]; break;
        case Kind::IQ2_XS:
            for (int i = 0; i < 4; ++i) {
                const unsigned u = p[2 * i] | unsigned(p[2 * i + 1]) << 8;
                f.grid[i] = uint16_t(u & 511), f.signs[i] = t.ksigns[u >> 9];
            }
            f.scale[0] = rest[r] & 15, f.scale[1] = rest[r] >> 4;
            break;
        case Kind::IQ2_S:
            for (int i = 0; i < 4; ++i) f.grid[i] = uint16_t(p[i] | (rest[2 * r] >> 2 * i & 3) << 8), f.signs[i] = p[4 + i];
            f.scale[0] = rest[2 * r + 1] & 15, f.scale[1] = rest[2 * r + 1] >> 4;
            break;
        case Kind::IQ3_XXS: for (int i = 0; i < 8; ++i) f.grid[i] = p[i]; break;
        case Kind::IQ3_S:
            for (int i = 0; i < 8; ++i) f.grid[i] = uint16_t(p[i] | (rest[32 + 2 * r] >> i & 1) << 8);
            for (int i = 0; i < 4; ++i) f.signs[i] = rest[4 * r + i];
            f.scale[0] = f.scale[1] = rest[33 + 2 * r];
            break;
        case Kind::MXFP4: break;
    }
    return f;
}
// its 32 signed grid values. (Entry and shift are not written into the ?: below: g++ 14.2 with -fsanitize=shift then takes them for one side from the
// other, where they were never set, and the checked program is wrong where this one is right)
FNX_HD void values(Kind k, const Fields& f, const Tabs& t, int8_t* v) {
    const int each = grid8(k) ? 8 : 4;   // values of an entry
    for (int j = 0; j < VALUES; ++j) {
        const int i = f.grid[j / each], at = 8 * (j % each);
        const uint64_t entry = grid8(k) ? (k == Kind::IQ2_XXS ? t.iq2xxs : k == Kind::IQ2_XS ? t.iq2xs : t.iq2s)[i] : (k == Kind::IQ3_XXS ? t.iq3xxs : t.iq3s)[i];
        const int g = int(entry >> at & 255);
        v[j] = int8_t(f.signs[j / 8] >> j % 8 & 1 ? -g : g);
    }
}
FNX_HD float unit_scale(Kind k, uint16_t d) { return xs_h2f(d) * step(k); }   // D
FNX_HD int weight(const Fields& f, int j) { return 2 * f.scale[j / 16] + 1; }
// the whole number a row-unit makes with 32 int8 activations
FNX_HD int sum(const Fields& f, const int8_t* v, const int8_t* q) {
    int s[2] = {0, 0};
    for (int j = 0; j < VALUES; ++j) s[j / 16] += int(v[j]) * int(q[j]);
    return weight(f, 0) * s[0] + weight(f, 16) * s[1];
}

}  // namespace fnx::iq
