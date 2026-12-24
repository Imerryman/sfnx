// The CPU expert pool's arithmetic, one value at a time: the scalar statement src/cpu_mx.inc's AVX2 kernels must equal
// bit for bit (tools/cpu_pool_test.cpp holds them to it at every thread count and entry order).
//
// An expert's rows on one part (FF blocks [b0, b1)) for one window row, x its q8_1 row (the device's: per 32 values an
// f16 scale d and 32 int8 q, block_q8_1):
//   gate / up row r:  acc = 0; for each block k in order: acc = fma(float(sum_j LUT[c_j] q_j), E8(e) * d_k, acc)
//                     (the integer sum is exact; E8(e) * d_k one f32 product; ggml's mx scale E8M0_TO_FP32_HALF)
//   h = act(gate, up) (exp_twin below, the same steps as the AVX2 exp)
//   h's block b (32 values): amax = max |h| over the values that are not a NaN (one loses to the value it meets);
//                     d = amax / 127 (f32, kept as f32: the CPU's own rows need no f16);
//                     q = round half away from zero (h / d), as the device's roundf, saturated to [-128, 127] and a NaN
//                     to 0; amax below H_AMAX_MIN (all zero, or denormal: d would flush to 0) or a NaN: q = 0, d = 0
//   down row n (its partial over the part's blocks): acc = 0; for b in b0 .. b1 - 1: acc = fma(float(tot), E8 * d_b, acc)
// A window row's partial output: acc = 0; for each entry holding the row, by ascending expert id: acc = fma(w, y, acc).
// No step depends on how the rows are grouped, which thread runs them or the order the entries come in.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "cpu_mailbox.hpp"
#include "numa_arena.hpp"

namespace fnx::cpu::ref {

// An h block whose amax sits below this has no scale worth dividing by: it is all zero, or denormal enough that
// amax / 127 flushes to zero. quant_h and cpu_mx.inc's quant32 both answer the zero block for it (and for a NaN amax),
// so neither divides by zero and neither depends on the thread's flush-to-zero flag.
constexpr float H_AMAX_MIN = 1.1754943508222875e-38f;

// ggml's kvalues_mxfp4 (e2m1 values doubled) and GGML_E8M0_TO_FP32_HALF (2^(e - 128), denormal below e = 2)
constexpr int8_t KV_MXFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
inline float e8_half(uint8_t e) {
    const uint32_t bits = e < 2 ? 0x00200000u << e : (uint32_t) (e - 1) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {   // subnormal: normalize
            int sh = 0;
            uint32_t mm = m;
            while (!(mm & 0x400u)) {
                mm <<= 1;
                ++sh;
            }
            bits = s | (uint32_t) (127 - 15 - sh + 1) << 23 | (mm & 0x3ffu) << 13;
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | m << 13;
    } else {
        bits = s | (e + 127 - 15) << 23 | m << 13;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
// round to nearest even, as __float2half and F16C's vcvtps2ph with rounding 0
inline uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    const int e = (int) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t) (s | 0x7c00u | (m ? 0x200u : 0));
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t h = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t) (s | h);
    }
    uint32_t h = (uint32_t) e << 10 | m >> 13;
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return (uint16_t) (s | h);
}

// e^x for the activations: Cephes' expf polynomial, the exponent added as an integer. The same steps, constants and
// roundings as cpu_mx.inc's exp8 (min / max as maxps / minps, round to nearest even, fused multiply-adds), so the
// two give the same bits. x is held to [-86, 88] (so 2^n stays normal): e^-86 ~ 4e-38 stands for anything smaller.
inline float exp_twin(float x) {
    x = x > -86.0f ? x : -86.0f;
    x = x < 88.0f ? x : 88.0f;
    const float n = std::nearbyint(x * 1.44269504088896341f);
    float r = std::fma(n, -0.693359375f, x);
    r = std::fma(n, 2.12194440e-4f, r);
    const float z = r * r;
    float p = 1.9875691500E-4f;
    p = std::fma(p, r, 1.3981999507E-3f);
    p = std::fma(p, r, 8.3334519073E-3f);
    p = std::fma(p, r, 4.1665795894E-2f);
    p = std::fma(p, r, 1.6666665459E-1f);
    p = std::fma(p, r, 5.0000001201E-1f);
    p = std::fma(p, z, r);
    p = p + 1.0f;
    uint32_t bits;
    std::memcpy(&bits, &p, 4);
    bits += (uint32_t) (int) n << 23;
    std::memcpy(&p, &bits, 4);
    return p;
}

// the activation of one FF value: SwiGLU (lim > 0: up clamped to [-lim, lim], gate to <= lim) or relu(c tanh(u/c))^2
// (lim = c; lim <= 0: relu(u)^2), g unused there
inline float act(Act a, float lim, float g, float u) {
    if (a == Act::SWIGLU) {
        if (lim > 0.0f) {
            g = g < lim ? g : lim;
            u = u > -lim ? u : -lim;
            u = u < lim ? u : lim;
        }
        const float e = exp_twin(-g);
        return g / (1.0f + e) * u;
    }
    float r;
    if (lim > 0.0f) {
        const float y = u * (1.0f / lim);
        const float e = exp_twin(y + y);
        const float t = 1.0f - 2.0f / (e + 1.0f);
        r = t * lim;
    } else {
        r = u;
    }
    r = r > 0.0f ? r : 0.0f;
    return r * r;
}

// one h block (32 values) as the down's int8 input: q, the f32 scale, -12 x the q's sum (the AVX2 kernel's bias fix).
// Sane h never reaches the clamp or the NaN rule; they are there so that a corrupt expert gives the same bits here and
// in quant32: cvtps_epi32 answers 0x80000000 for an infinite quotient and for a NaN, whose saturating packs land on
// -128, while casting one to int here is undefined and the clamp below would give +127 for +inf.
inline void quant_h(const float* h, int8_t* q, float* d, int32_t* c) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = std::fabs(h[j]);   // a NaN loses to the amax it meets (the kernel reads one as 0)
        amax = a > amax ? a : amax;
    }
    if (!(amax >= H_AMAX_MIN)) {   // all zero, denormal, or a NaN block
        std::memset(q, 0, 32);
        *d = 0.0f;
        *c = 0;
        return;
    }
    const float dd = amax / 127.0f;
    int s = 0;
    for (int j = 0; j < 32; ++j) {
        float r = std::round(h[j] / dd);   // an infinite quotient stays infinite, a NaN stays NaN
        if (!(r == r)) r = 0.0f;           // a NaN reads as 0 (the kernel's and with its own equality)
        r = r < -128.0f ? -128.0f : r > 127.0f ? 127.0f : r;   // saturate before the cast, never on its result
        q[j] = (int8_t) (int) r;
        s += q[j];
    }
    *d = dd;
    *c = -12 * s;
}

// a row of n values as the device's q8_1 row (kernels.cu k_quantize: d = amax / 127, roundf(x / d), d and the
// values' sum as f16), for the tests' inputs (the cards divide with fast math: their bits may differ in a last place)
inline void q81_row(const float* x, int n, uint8_t* out) {
    for (int b = 0; b < n / 32; ++b) {
        const float* v = x + (size_t) b * 32;
        uint8_t* blk = out + (size_t) b * 36;
        float amax = 0.0f, sum = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::fabs(v[j]) > amax ? std::fabs(v[j]) : amax;
            sum += v[j];
        }
        const float d = amax / 127.0f;
        for (int j = 0; j < 32; ++j) blk[4 + j] = (uint8_t) (int8_t) (amax == 0.0f ? 0 : (int) std::round(v[j] / d));
        const uint16_t hd = float_to_half(d), hs = float_to_half(sum);
        std::memcpy(blk, &hd, 2);
        std::memcpy(blk + 2, &hs, 2);
    }
}

// sum_j LUT[c_j] q_j of one MXFP4 block against 32 int8 values
inline int block_tot(const uint8_t* w, const int8_t* q) {
    int s = 0;
    for (int j = 0; j < 16; ++j) {
        s += KV_MXFP4[w[1 + j] & 15] * q[j];
        s += KV_MXFP4[w[1 + j] >> 4] * q[j + 16];
    }
    return s;
}

// a gate / up row (kb blocks) against a q8_1 row
inline float row_q81(const uint8_t* w, const uint8_t* x, int kb) {
    float acc = 0.0f;
    for (int k = 0; k < kb; ++k) {
        const uint8_t* wb = w + (size_t) k * 17;
        const uint8_t* xb = x + (size_t) k * 36;
        uint16_t hd;
        std::memcpy(&hd, xb, 2);
        const float s = e8_half(wb[0]) * half_to_float(hd);
        acc = std::fma((float) block_tot(wb, (const int8_t*) (xb + 4)), s, acc);
    }
    return acc;
}

// one expert's matrices in the GGUF's layout
struct Expert {
    const uint8_t* gate = nullptr;   // ff rows of k_in / 32 blocks (null when ungated)
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;   // n_out rows of ff / 32 blocks
};

// the partial output y[n_out] of expert ex for one window row (its q8_1 row x), on the FF blocks [b0, b1)
inline void expert_part(const ExpertShape& s, float lim, const Expert& ex, const uint8_t* x, int b0, int b1, float* y) {
    const int nbp = b1 - b0, kb = s.kb();
    std::vector<float> h((size_t) nbp * 32);
    for (int r = 0; r < nbp * 32; ++r) {
        const size_t row = (size_t) (b0 * 32 + r);
        const float u = row_q81(ex.up + row * s.row_bytes_in(), x, kb);
        const float g = s.gated ? row_q81(ex.gate + row * s.row_bytes_in(), x, kb) : 0.0f;
        h[(size_t) r] = act(s.act, lim, g, u);
    }
    std::vector<int8_t> hq((size_t) nbp * 32);
    std::vector<float> hd((size_t) nbp);
    std::vector<int32_t> hc((size_t) nbp);
    for (int b = 0; b < nbp; ++b) quant_h(&h[(size_t) b * 32], &hq[(size_t) b * 32], &hd[(size_t) b], &hc[(size_t) b]);
    for (int n = 0; n < s.n_out; ++n) {
        const uint8_t* row = ex.down + (size_t) n * s.row_bytes_ff();
        float acc = 0.0f;
        for (int b = 0; b < nbp; ++b) {
            const uint8_t* wb = row + (size_t) (b0 + b) * 17;
            acc = std::fma((float) block_tot(wb, &hq[(size_t) b * 32]), e8_half(wb[0]) * hd[(size_t) b], acc);
        }
        y[n] = acc;
    }
}

// a whole request: out[p] + t * stride for every part p and every row t with an entry; returns those rows' mask.
// part(p, i, t, y): entry i's partial output y[n_out] on part p for window row t
template <class Part>
uint32_t batch_of(int n_out, int parts, const MbEnt* ent, int nent, float* const* out, size_t stride, Part&& part) {
    std::vector<int> ord((size_t) nent);
    for (int i = 0; i < nent; ++i) ord[(size_t) i] = i;
    for (int i = 1; i < nent; ++i)   // by expert id (insertion sort: a handful of entries)
        for (int j = i; j > 0 && ent[ord[(size_t) j]].expert < ent[ord[(size_t) j - 1]].expert; --j) std::swap(ord[(size_t) j], ord[(size_t) j - 1]);
    uint32_t mask = 0;
    for (int i = 0; i < nent; ++i)
        for (int k = 0; k < ent[i].n; ++k) mask |= 1u << ent[i].row[k];
    std::vector<float> y((size_t) n_out);
    for (int p = 0; p < parts; ++p)
        for (int t = 0; t < MB_ROWS; ++t) {
            if (!(mask >> t & 1)) continue;
            float* o = out[p] + (size_t) t * stride;
            for (int n = 0; n < n_out; ++n) o[n] = 0.0f;
            for (int oi = 0; oi < nent; ++oi) {
                const MbEnt& e = ent[ord[(size_t) oi]];
                for (int k = 0; k < e.n; ++k) {
                    if (e.row[k] != t) continue;
                    part(p, ord[(size_t) oi], t, y.data());
                    for (int n = 0; n < n_out; ++n) o[n] = std::fma(e.w[k], y[(size_t) n], o[n]);
                }
            }
        }
    return mask;
}
// the parts' FF blocks [b0[p], b1[p]); ex[i] is entry i's expert
inline uint32_t batch(const ExpertShape& s, float lim, int parts, const int* b0, const int* b1, const uint8_t* xq,
                      size_t xq_row, const MbEnt* ent, int nent, const Expert* ex, float* const* out, size_t stride) {
    return batch_of(s.n_out, parts, ent, nent, out, stride,
                    [&](int p, int i, int t, float* y) { expert_part(s, lim, ex[i], xq + (size_t) t * xq_row, b0[p], b1[p], y); });
}

}  // namespace fnx::cpu::ref
