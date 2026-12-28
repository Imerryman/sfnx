#pragma once

#include "../src/vtq_units.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef FNX_VTQ_REFERENCE
#include <vtq.h>
#endif

inline void check_vtq_units() {
    using namespace fnx;
    const auto require = [](bool cond, const char* what) {
        if (!cond) throw std::runtime_error(what);
    };
    static_assert(vtq::slot(0, 72, 5120, 5120).bytes == 11612160);
    static_assert(vtq::slot(0, 26, 5120, 5120).bytes == 4300800);
    static_assert(vtq::slot(26, 52, 5120, 5120).bytes == 4300800);
    static_assert(vtq::slot(52, 62, 5120, 5120).bytes == 1720320);
    static_assert(vtq::slot(62, 72, 5120, 5120).bytes == 1720320);

    std::mt19937 random(65);
    const auto bytes = [&](auto& buf) { for (auto& x : buf) x = uint8_t(random()); };
    constexpr int cols = 384, rows = 16, ff = 384;
    std::vector<uint8_t> canonical(vtq::gu_unit(cols)), packed(canonical.size()), taken(canonical.size());
    bytes(canonical);
    vtq::pack_gu(canonical.data(), cols, packed.data());
    vtq::take_gu(taken.data(), cols, packed.data());
    require(canonical == taken, "VTQ gate/up canonical round trip");
    for (int row = 0; row < 32; ++row)
        for (int b = 0; b < cols / vtq::BLOCK; ++b) {
            const uint8_t* blk = canonical.data() + size_t(row) * vtq::row_bytes(cols) + size_t(b) * vtq::BLOCK_BYTES;
            const uint8_t* tile = packed.data() + vtq::gu_tile(row / 8, b, cols);
            int16_t a[vtq::BLOCK], t[vtq::BLOCK];
            vtq::decode_rotated(blk, a);
            vtq::decode_rotated(tile, row % 8, t);
            require(std::equal(std::begin(a), std::end(a), t) && vtq::read16(blk) == vtq::scale_bits(tile, row % 8),
                    "VTQ packed tile fields");
        }

    canonical.resize(rows * vtq::row_bytes(ff));
    bytes(canonical);
    for (int first = 0; first < ff / 32; ++first)
        for (int end = first + 1; end <= ff / 32; ++end) {
            const int first_block = vtq::dn_first(first), blocks = vtq::dn_count(first, end);
            require(blocks == ((end + 3) / 4) - (first / 4), "VTQ down disk block span");
            packed.assign(size_t(blocks) * vtq::dn_block(rows), 0);
            taken.assign(canonical.size(), 0);
            for (int b = 0; b < blocks; ++b) {
                uint8_t* to = packed.data() + vtq::dn_tile(b, 0, rows);
                vtq::pack_dn(canonical.data(), rows, ff, first_block + b, to);
                vtq::take_dn(taken.data(), rows, ff, first_block + b, to);
            }
            for (int r = 0; r < rows; ++r)
                for (int b = 0; b < ff / vtq::BLOCK; ++b) {
                    const size_t at = size_t(r) * vtq::row_bytes(ff) + size_t(b) * vtq::BLOCK_BYTES;
                    for (size_t i = at; i < at + vtq::BLOCK_BYTES; ++i)
                        require(taken[i] == (b >= first_block && b < first_block + blocks ? canonical[i] : 0),
                                "VTQ down canonical round trip at a 32-column cut");
                }
        }

    uint8_t block[vtq::BLOCK_BYTES] = {0, 0x3c};   // d=1, bank zero and index zero in every step
    int16_t v[vtq::BLOCK];
    vtq::decode_rotated(block, v);
    for (int i = 0; i < vtq::BLOCK; ++i)
        require(v[i] == (i % 8 < 4 ? 53 : 70) - 128, "VTQ zero codeword");
    float decoded[vtq::BLOCK];
    vtq::decode_block(block, decoded);
    for (int i = 0; i < vtq::BLOCK; ++i) {
        const float want = i % 64 == 0 ? 266.0f : i % 64 == 4 ? 34.0f : 0.0f;
        require(decoded[i] == want, "VTQ inverse transform and scale");
    }
    for (uint16_t d : {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0xfbff}) {
        block[0] = uint8_t(d);
        block[1] = uint8_t(d >> 8);
        vtq::decode_block(block, decoded);
        require(decoded[0] == 4256 * vtq::unit_scale(d), "VTQ edge scale");
    }

#ifdef FNX_VTQ_REFERENCE
    namespace reference = vx::quant::vtq;
    // Every 20-bit codeword in each incoming trellis state, including both cosets.
    for (unsigned state = 0; state < 4; ++state) {
        block[2] = uint8_t((state & 1) * 2 + (state >> 1) * 8);
        block[3] = 0;
        for (unsigned word = 0; word < (1u << 20); ++word) {
            block[4] = uint8_t(word);
            block[5] = uint8_t(word >> 8);
            block[34] = uint8_t((word >> 16) << 4);
            vtq::decode_rotated(block, v);
            int ref_state = int(state);
            uint32_t lo, hi;
            reference::decode_step_t2p5(uint16_t(word), word >> 16, ref_state, lo, hi);
            for (int j = 0; j < 4; ++j) {
                require(v[8 + j] == int((lo >> (8 * j)) & 255) - 128, "VTQ reference low codeword");
                require(v[12 + j] == int((hi >> (8 * j)) & 255) - 128, "VTQ reference high codeword");
            }
        }
    }
    for (uint16_t d : {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0xfbff, 0x7c00, 0x7e00}) {
        for (int sample = 0; sample < 256; ++sample) {
            bytes(block);
            block[0] = uint8_t(d);
            block[1] = uint8_t(d >> 8);
            float want[vtq::BLOCK];
            reference::dequant_block<reference::kVTQ_T2P5>(block, want);
            vtq::decode_block(block, decoded);
            for (int i = 0; i < vtq::BLOCK; ++i)
                require(decoded[i] == want[i] || (std::isnan(decoded[i]) && std::isnan(want[i])),
                        "VTQ full decode against CUDAXceed");
            if ((d & 0x7c00) == 0x7c00) continue;
            vtq::decode_rotated(block, v);
            vtq::inverse_half(v);
            vtq::inverse_half(v + 64);
            int8_t q[32];
            for (auto& x : q) x = int8_t(int(random() % 255) - 127);
            for (int u = 0; u < 4; ++u) {
                double dot = 0;
                for (int i = 0; i < 32; ++i) dot += double(want[32 * u + i]) * q[i];
                require(double(vtq::unit_scale(d)) * vtq::sum(v + 32 * u, q) == dot, "VTQ reference row-unit dot");
            }
        }
    }
#endif
}
