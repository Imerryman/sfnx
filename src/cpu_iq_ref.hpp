// The CPU expert pool's arithmetic for experts in i-quants (src/iq_units.hpp), one value at a time: what src/cpu_iq.inc's AVX2 kernels must
// equal bit for bit (tools/cpu_iq_test.cpp), as src/cpu_mx_ref.hpp is for MXFP4. It reads the file's own bytes and not the arena's units,
// so that a unit packed or found wrongly shows as well.
//
// For one window row, x its q8_1 row, on one part (FF blocks [b0, b1)):
//   gate / up row r:  acc = 0; for each row-unit k in order: acc = fma(float(sum), D x d_k, acc)
//                     (sum: iq::sum's whole number, scales in it, so that f32 holds it; D: iq::unit_scale; D x d_k one f32 product)
//   h:                cpu_mx_ref.hpp's act and quant_h, for every kind of down
//   down row n:       acc = 0; for b in b0 .. b1 - 1: acc = fma(float(sum), D x d_b, acc), D that of the 256-column block b lies in
// An activation of -128 counts as -127: the cards and quant_h divide a block by its largest / 127 and make none, and the kernels' 16-bit
// sums, full to the last unit with IQ2's three 43s, have no room for one.
#pragma once

#include "cpu_mx_ref.hpp"
#include "iq_units.hpp"

namespace fnx::cpu::ref {

// row-unit c (0 .. 7) of a file's block of 256 values against 32 activations of scale e, added to acc
inline float iq_add(iq::Kind k, const uint8_t* block, int c, const int8_t* q, float e, const iq::Tabs& t, float acc) {
    uint8_t a[iq::A_BYTES] = {}, rest[48] = {};
    iq::put(k, block, c, 0, a, rest);
    const iq::Fields f = iq::fields(k, a, rest, 0, t);
    int8_t v[iq::VALUES], x[iq::VALUES];
    iq::values(k, f, t, v);
    for (int j = 0; j < iq::VALUES; ++j) x[j] = q[j] < -127 ? (int8_t) -127 : q[j];
    uint16_t d;
    std::memcpy(&d, block, 2);
    const float s = iq::unit_scale(k, d) * e;
    return std::fma((float) iq::sum(f, v, x), s, acc);
}

// a gate / up row of cols values (the file's blocks) against a q8_1 row
inline float iq_row_q81(iq::Kind k, const uint8_t* w, const uint8_t* x, int cols, const iq::Tabs& t) {
    float acc = 0.0f;
    for (int u = 0; u < cols / 32; ++u) {
        const uint8_t* xb = x + (size_t) u * 36;
        uint16_t d;
        std::memcpy(&d, xb, 2);
        acc = iq_add(k, w + (size_t) (u / 8) * iq::block_bytes(k), u % 8, (const int8_t*) (xb + 4), half_to_float(d), t, acc);
    }
    return acc;
}

// expert_part (cpu_mx_ref.hpp) for a layer of these kinds; ex: its matrices as the file has them
inline void iq_expert_part(const ExpertShape& s, const LayerKinds& kd, float lim, const Expert& ex, const uint8_t* x, int b0, int b1, const iq::Tabs& t, float* y) {
    const int nbp = b1 - b0;
    const bool gu = kd.gu != iq::Kind::MXFP4, dn = kd.dn != iq::Kind::MXFP4;
    const size_t row = (size_t) s.k_in / 32 * iq::block_bytes(kd.gu) / 8, drow = (size_t) s.ff / 32 * iq::block_bytes(kd.dn) / 8;
    const auto gu_row = [&](const uint8_t* m, size_t r) { return gu ? iq_row_q81(kd.gu, m + r * row, x, s.k_in, t) : row_q81(m + r * row, x, s.kb()); };
    std::vector<int8_t> hq((size_t) nbp * 32);
    std::vector<float> hd((size_t) nbp);
    for (int b = 0; b < nbp; ++b) {
        float h[32];
        for (int r = 0; r < 32; ++r) {
            const size_t at = (size_t) (b0 + b) * 32 + (size_t) r;
            const float u = gu_row(ex.up, at), g = s.gated ? gu_row(ex.gate, at) : 0.0f;
            h[r] = act(s.act, lim, g, u);
        }
        int32_t c;
        quant_h(h, &hq[(size_t) b * 32], &hd[(size_t) b], &c);
    }
    for (int n = 0; n < s.n_out; ++n) {
        const uint8_t* w = ex.down + (size_t) n * drow;
        float acc = 0.0f;
        for (int b = 0; b < nbp; ++b) {
            const int8_t* q = &hq[(size_t) b * 32];
            const uint8_t* wb = w + (size_t) (b0 + b) * 17;
            if (dn) acc = iq_add(kd.dn, w + (size_t) ((b0 + b) / 8) * iq::block_bytes(kd.dn), (b0 + b) % 8, q, hd[(size_t) b], t, acc);
            else acc = std::fma((float) block_tot(wb, q), e8_half(wb[0]) * hd[(size_t) b], acc);
        }
        y[n] = acc;
    }
}

}  // namespace fnx::cpu::ref
