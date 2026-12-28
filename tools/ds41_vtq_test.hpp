// Host references shared by the card check and the window emulator.
#pragma once

#include "../src/vtq_units.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef FNX_DIR
#define FNX_DIR "."
#endif

namespace vtq_test {
namespace vtq = fnx::vtq;
constexpr float LIM = 10.f;

struct Rng {
    unsigned seed = 0x9e3779b9u;
    unsigned next() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        return seed ^= seed << 5;
    }
};

inline std::vector<uint8_t> samples() {
    const std::string path = "data/ds41-layout/official-VTQ-T2P5-samples.bin";
    std::vector<uint8_t> bytes(64 * vtq::BLOCK_BYTES);
    std::ifstream f(path, std::ios::binary);
    if (!f) f.open(std::string(FNX_DIR) + "/" + path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) || f.peek() != EOF)
        throw std::runtime_error("bad VTQ fixture: " + path);
    return bytes;
}

inline std::vector<uint8_t> matrix(int rows, int cols, const std::vector<uint8_t>& sample, int arm, Rng& rng) {
    const int groups[3] = {0, 4, 2};  // gate/up/down groups in the official fixture
    std::vector<uint8_t> out(size_t(rows) * vtq::row_bytes(cols));
    for (size_t b = 0; b < out.size() / vtq::BLOCK_BYTES; ++b) {
        const size_t group = (arm == 0 && b % 4 >= 2 ? 6 : groups[arm]) + b % 2;
        uint8_t* dst = out.data() + b * vtq::BLOCK_BYTES;
        std::memcpy(dst, sample.data() + (8 * group + b / 4 % 8) * vtq::BLOCK_BYTES, vtq::BLOCK_BYTES);
        if (b % 7 == 0) {
            for (size_t j = 2; j < vtq::BLOCK_BYTES; ++j) dst[j] = uint8_t(rng.next());
            const unsigned scale = 0x0800u + rng.next() % 0x1800u;
            dst[0] = uint8_t(scale);
            dst[1] = uint8_t(scale >> 8);
        }
    }
    return out;
}

inline std::vector<uint8_t> packed(int n, int ff, int first, int width, const uint8_t* g, const uint8_t* u, const uint8_t* d) {
    const int f0 = first / 32, f1 = (first + width) / 32;
    const vtq::Slot slot = vtq::slot(f0, f1, n, n);
    std::vector<uint8_t> out(slot.bytes);
    for (int f = f0; f < f1; ++f) {
        const size_t dst = size_t(f - f0) * vtq::gu_unit(n), src = size_t(f) * vtq::gu_unit(n);
        vtq::pack_gu(g + src, n, out.data() + dst);
        vtq::pack_gu(u + src, n, out.data() + slot.up + dst);
    }
    for (int b = 0; b < vtq::dn_count(f0, f1); ++b)
        vtq::pack_dn(d, n, ff, vtq::dn_first(f0) + b, out.data() + slot.down + size_t(b) * vtq::dn_block(n));
    return out;
}

struct Weights {
    std::vector<int16_t> coeff;
    std::vector<float> scale;
    const uint8_t* canonical;
    int cols, full_cols, first_col;
    // Decode canonical bytes via the scalar layout and format contract.
    Weights(const uint8_t* bytes, int rows, int width, int first, int count) :
        coeff(size_t(rows) * count), scale(size_t(rows) * (count / 32)),
        canonical(bytes), cols(count), full_cols(width), first_col(first) {
        const int b0 = first / vtq::BLOCK, b1 = (first + count - 1) / vtq::BLOCK;
        for (int r = 0; r < rows; ++r) {
            for (int b = b0; b <= b1; ++b) {
                const uint8_t* block = bytes + size_t(r) * vtq::row_bytes(width) + size_t(b) * vtq::BLOCK_BYTES;
                uint8_t tile[vtq::TILE_BYTES];
                for (int q = 0; q < 4; ++q) {
                    std::memcpy(tile + vtq::base_offset(q, 0), block + 2 + 8 * q, 8);
                    std::memcpy(tile + vtq::high_offset(q, 0), block + 34 + 2 * q, 2);
                }
                int16_t v[vtq::BLOCK];
                vtq::decode(tile, 0, v);
                const int lo = std::max(first, b * vtq::BLOCK), hi = std::min(first + count, (b + 1) * vtq::BLOCK);
                std::memcpy(coeff.data() + size_t(r) * cols + lo - first, v + lo - b * vtq::BLOCK, size_t(hi - lo) * sizeof(int16_t));
                for (int c = lo; c < hi; c += 32) scale[(size_t(r) * cols + c - first) / 32] = vtq::unit_scale(vtq::read16(block));
            }
        }
    }

    float dot(int row, const int8_t* x, const float* xd) const {
        float acc = 0.f;
        const size_t base = size_t(row) * cols;
        for (int c = 0; c < cols; c += 32)
            acc = std::fma(float(vtq::sum(coeff.data() + base + c, x + c)), scale[(base + c) / 32] * xd[c / 32], acc);
        return acc;
    }
};

inline float swiglu(float g, float u, float pw) {
    const float gv = std::fmin(g, LIM), uv = std::fmin(std::fmax(u, -LIM), LIM);
    const float e = std::exp(gv >= 0.f ? -gv : gv);
    return gv * ((gv >= 0.f ? 1.f : e) / (1.f + e)) * uv * pw;
}
}  // namespace vtq_test
