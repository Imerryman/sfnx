// src/cpu_mx.inc - the CPU expert pool's AVX2 kernels (Broadwell: AVX2, FMA, F16C, no AVX-512), included once by
// src/cpu_pool.cpp after <immintrin.h>. Their arithmetic is src/cpu_mx_ref.hpp's, bit for bit.
//
// MXFP4 rows, 8 weight rows a call: a step takes one 32-value block of each row, decoded once for every activation
// row of the call (an entry's window rows: each expert's weights are read once for all of them). The codes go through
// a pshufb table as LUT + 12 (0 .. 24, unsigned), so vpmaddubsw / vpmaddwd sum them against the int8 activations
// exactly; each activation block's -12 x (sum of its values) puts the bias back. The table, the bias and the pair
// products are Maya's (src/ds4/ds4_mx_kern.inc, MIT, Copyright (c) 2026 Peasant Smith and the Project Maya
// contributors). Here a lane is a weight row, not a block: pair p holds rows p and p + 4, so the hadd tree leaves row
// i's block sum in lane i and a row's dot is one lane's chain of fused multiply-adds, block after block, with no
// horizontal sum at its end and no dependence on how the rows are grouped.

namespace mx {

// up to 8 activation rows of a call: block k's 32 int8 values at q[t] + k * qs, its scale d[t][k], its -12 x sum c[t][k]
struct Rows {
    const int8_t* q[MB_ENT_ROWS];
    const float* d[MB_ENT_ROWS];
    const int32_t* c[MB_ENT_ROWS];
    size_t qs = 32;
};

inline __m256i lut12() {
    return _mm256_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,   //
                            12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
}

// 8 blocks decoded (b[i]: row i's block): a1 / a2 of pair p are rows p and p + 4, values 0..15 / 16..31 as code + 12;
// dw the 8 scales
struct Dec {
    __m256i a1[4], a2[4];
    __m256 dw;
};
inline void decode8(const uint8_t* const* b, Dec& D, const __m256i lut, const __m256i m4, const float* e8) {
    for (int p = 0; p < 4; ++p) {
        const __m256i c = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (b[p] + 1))),
                                                  _mm_loadu_si128((const __m128i*) (b[p + 4] + 1)), 1);
        D.a1[p] = _mm256_shuffle_epi8(lut, _mm256_and_si256(c, m4));
        D.a2[p] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
    }
    D.dw = _mm256_setr_ps(e8[b[0][0]], e8[b[1][0]], e8[b[2][0]], e8[b[3][0]], e8[b[4][0]], e8[b[5][0]], e8[b[6][0]], e8[b[7][0]]);
}

// The same E8M0 half-scales as ref::e8_half, including exponents 0 and 1.
inline __m256 packed_scales(const uint8_t* src) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) src));
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i tiny = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    const __m256i subnormal = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, tiny, subnormal));
}

inline void decode_packed8(const uint8_t* src, Dec& D, const __m256i lut, const __m256i m4) {
    D.dw = packed_scales(src);
    for (int p = 0; p < 4; ++p) {
        const __m256i c = _mm256_loadu_si256((const __m256i*) (src + 8 + p * 32));
        D.a1[p] = _mm256_shuffle_epi8(lut, _mm256_and_si256(c, m4));
        D.a2[p] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
    }
}

// the 8 rows' sums against one activation block (x: its 32 int8, c: -12 x their sum), exact, as f32 (|sum| < 2^16)
inline __m256 tot8(const Dec& D, const int8_t* x, int32_t c) {
    const __m256i x1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x));
    const __m256i x2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (x + 16)));
    const __m256i one = _mm256_set1_epi16(1);
    __m256i s[4];
    for (int p = 0; p < 4; ++p)
        s[p] = _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(D.a1[p], x1), _mm256_maddubs_epi16(D.a2[p], x2)), one);
    // (pair p: lanes 0-3 row p's four partial sums, 4-7 row p + 4's; two hadds a level: rows 0 1 2 3 | 4 5 6 7)
    const __m256i u = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
    return _mm256_cvtepi32_ps(_mm256_add_epi32(u, _mm256_set1_epi32(c)));
}

// gate / up: y[t][i] = row i . activation row t0 + t, for 8 rows (row i at w + i * rb, kb blocks) and NT rows, block
// after block (src/cpu_mx_ref.hpp row_q81); y[t] gets the 8 rows' values
template <int NT, bool Packed>
void rows8(const uint8_t* w, size_t rb, int kb, const Rows& x, int t0, float* const* y, int pf, const float* e8) {
    const __m256i lut = lut12(), m4 = _mm256_set1_epi8(0x0f);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const uint8_t* b[8];
    for (int i = 0; i < 8; ++i) b[i] = w + (size_t) i * rb;
    for (int k = 0; k < kb; ++k) {
        Dec D;
        if constexpr (Packed) {
            const uint8_t* src = w + size_t(k) * 136;
            if (pf > 0 && size_t(pf) + 64 < size_t(kb - k) * 136) {
                _mm_prefetch((const char*) src + pf, _MM_HINT_T0);
                _mm_prefetch((const char*) src + pf + 64, _MM_HINT_T0);
            }
            decode_packed8(src, D, lut, m4);
        } else {
            if (pf > 0) {   // each row's stream a line ahead every 4 steps (68 bytes): two rows a step
                _mm_prefetch((const char*) b[k & 3] + pf, _MM_HINT_T0);
                _mm_prefetch((const char*) b[(k & 3) + 4] + pf, _MM_HINT_T0);
            }
            decode8(b, D, lut, m4, e8);
            for (int i = 0; i < 8; ++i) b[i] += 17;
        }
        for (int t = 0; t < NT; ++t) {
            const int tt = t0 + t;
            const __m256 s = _mm256_mul_ps(D.dw, _mm256_set1_ps(x.d[tt][k]));
            acc[t] = _mm256_fmadd_ps(tot8(D, x.q[tt] + (size_t) k * x.qs, x.c[tt][k]), s, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) _mm256_storeu_ps(y[t], acc[t]);
}

// down: out[t][n] for the 8 ng rows of a band, block after block over the part's nb blocks (block b's rows at
// w0 + b * bs, row n's block at + 17 n, the band's rows contiguous): out[t] = sum over b of row n's block b against
// activation row t0 + t's block b (src/cpu_mx_ref.hpp expert_part). Block-outer, so a job streams each block's rows
// in turn; the next block's rows are prefetched while this one's are summed
template <int NT, bool Packed>
void band8(const uint8_t* w0, size_t bs, int nb, int ng, const Rows& x, int t0, float* const* out, int pf, const float* e8) {
    const __m256i lut = lut12(), m4 = _mm256_set1_epi8(0x0f);
    for (int t = 0; t < NT; ++t)
        for (int g = 0; g < ng; ++g) _mm256_storeu_ps(out[t] + (size_t) g * 8, _mm256_setzero_ps());
    for (int b = 0; b < nb; ++b) {
        const uint8_t* ch = w0 + (size_t) b * bs;
        const uint8_t* nx = pf > 0 && b + 1 < nb ? ch + bs : nullptr;
        const int8_t* xq[NT];
        float xd[NT];
        int32_t xc[NT];
        for (int t = 0; t < NT; ++t) {
            xq[t] = x.q[t0 + t] + (size_t) b * x.qs;
            xd[t] = x.d[t0 + t][b];
            xc[t] = x.c[t0 + t][b];
        }
        for (int g = 0; g < ng; ++g) {
            const uint8_t* base = ch + (size_t) g * 136;
            if (nx) {
                _mm_prefetch((const char*) nx + (size_t) g * 136, _MM_HINT_T0);
                _mm_prefetch((const char*) nx + (size_t) g * 136 + 64, _MM_HINT_T0);
            }
            Dec D;
            if constexpr (Packed) decode_packed8(base, D, lut, m4);
            else {
                const uint8_t* bp[8] = {base, base + 17, base + 34, base + 51, base + 68, base + 85, base + 102, base + 119};
                decode8(bp, D, lut, m4, e8);
            }
            for (int t = 0; t < NT; ++t) {
                float* o = out[t] + (size_t) g * 8;
                const __m256 s = _mm256_mul_ps(D.dw, _mm256_set1_ps(xd[t]));
                _mm256_storeu_ps(o, _mm256_fmadd_ps(tot8(D, xq[t], xc[t]), s, _mm256_loadu_ps(o)));
            }
        }
    }
}

// a q8_1 row's block scales as f32 and -12 x each block's sum
inline void prep_row(const uint8_t* x, int kb, float* d, int32_t* c) {
    const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
    for (int k = 0; k < kb; ++k) {
        const uint8_t* blk = x + (size_t) k * 36;
        uint16_t h;
        std::memcpy(&h, blk, 2);
        d[k] = _cvtsh_ss(h);
        const __m256i v = _mm256_loadu_si256((const __m256i*) (blk + 4));
        const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, v), one16);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xb1));
        c[k] = -12 * _mm_cvtsi128_si32(s4);
    }
}

// e^x, src/cpu_mx_ref.hpp's exp_twin step for step
inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-86.0f)), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693359375f), x);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(2.12194440e-4f), r);
    const __m256 z = _mm256_mul_ps(r, r);
    __m256 p = _mm256_set1_ps(1.9875691500E-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507E-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073E-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894E-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459E-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201E-1f));
    p = _mm256_fmadd_ps(p, z, r);
    p = _mm256_add_ps(p, _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23);
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), e));
}

// 8 FF values' activation (src/cpu_mx_ref.hpp act)
inline __m256 act8(Act a, float lim, __m256 g, __m256 u) {
    const __m256 one = _mm256_set1_ps(1.0f);
    if (a == Act::SWIGLU) {
        if (lim > 0.0f) {
            const __m256 L = _mm256_set1_ps(lim);
            g = _mm256_min_ps(g, L);
            u = _mm256_min_ps(_mm256_max_ps(u, _mm256_set1_ps(-lim)), L);
        }
        const __m256 e = exp8(_mm256_xor_ps(g, _mm256_set1_ps(-0.0f)));
        return _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, e)), u);
    }
    __m256 r = u;
    if (lim > 0.0f) {
        const __m256 y = _mm256_mul_ps(u, _mm256_set1_ps(1.0f / lim));
        const __m256 e = exp8(_mm256_add_ps(y, y));
        const __m256 t = _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, one)));
        r = _mm256_mul_ps(t, _mm256_set1_ps(lim));
    }
    r = _mm256_max_ps(r, _mm256_setzero_ps());
    return _mm256_mul_ps(r, r);
}

// one h block (32 f32) as int8 values, the f32 scale and -12 x their sum (src/cpu_mx_ref.hpp quant_h). Two rules keep
// it the twin's for the h a sane expert never makes (a corrupt one, or an earlier overflow):
//   a NaN reads as 0, in amax too (the twin's `a > amax ? a : amax` skips one, which a maxps tree cannot: a NaN in one
//   operand returns the other, so it would vanish or stand depending on the lane it landed in);
//   the rounded value saturates to the int8 range before cvtps_epi32, whose answer for an infinite quotient and for a
//   NaN is 0x80000000 and whose saturating packs turn both into -128, where the twin's clamp gives +127.
// amax below H_AMAX_MIN (all zero, denormal, or a NaN) is the zero block: dd would flush to 0, so nothing divides by
// it and the bits do not depend on the worker's flush-to-zero flag. Finite h of any sane scale keeps every bit it had.
inline void quant32(const float* h, int8_t* q, float* d, int32_t* c) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 v0 = _mm256_loadu_ps(h), v1 = _mm256_loadu_ps(h + 8), v2 = _mm256_loadu_ps(h + 16), v3 = _mm256_loadu_ps(h + 24);
    // |v| with a NaN read as 0
    auto mag = [&](const __m256 v) { return _mm256_and_ps(_mm256_andnot_ps(sign, v), _mm256_cmp_ps(v, v, _CMP_EQ_OQ)); };
    const __m256 m = _mm256_max_ps(_mm256_max_ps(mag(v0), mag(v1)), _mm256_max_ps(mag(v2), mag(v3)));
    __m128 m2 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m2 = _mm_max_ps(m2, _mm_movehl_ps(m2, m2));
    m2 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    const float amax = _mm_cvtss_f32(m2);
    if (!(amax >= ref::H_AMAX_MIN)) {   // all zero, denormal, or a NaN block
        std::memset(q, 0, 32);
        *d = 0.0f;
        *c = 0;
        return;
    }
    const float dd = amax / 127.0f;
    const __m256 vd = _mm256_set1_ps(dd), half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.0f);
    const __m256 n128 = _mm256_set1_ps(-128.0f), p127 = _mm256_set1_ps(127.0f);
    // round half away from zero (std::round): the truncation, plus the sign's 1 where the dropped part is >= 1/2
    auto rnd = [&](__m256 v) {
        const __m256 y = _mm256_div_ps(v, vd);
        const __m256 t = _mm256_round_ps(y, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        const __m256 f = _mm256_andnot_ps(sign, _mm256_sub_ps(y, t));
        const __m256 adj = _mm256_and_ps(_mm256_cmp_ps(f, half, _CMP_GE_OQ), _mm256_or_ps(_mm256_and_ps(y, sign), one));
        const __m256 r = _mm256_add_ps(t, adj);   // still a float: infinite for an infinite h, NaN for its own
        const __m256 s = _mm256_and_ps(r, _mm256_cmp_ps(r, r, _CMP_EQ_OQ));   // a NaN to 0
        return _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(s, n128), p127));
    };
    const __m256i q0 = rnd(v0), q1 = rnd(v1), q2 = rnd(v2), q3 = rnd(v3);
    const __m256i pk = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3)),
                                                   _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256((__m256i*) q, pk);
    const __m256i s = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xb1));
    *d = dd;
    *c = -12 * _mm_cvtsi128_si32(s4);
}

}  // namespace mx
