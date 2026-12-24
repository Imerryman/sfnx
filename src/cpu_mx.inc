// src/cpu_mx.inc - the CPU expert pool's kernels, included once by src/cpu_pool.cpp after <immintrin.h>. Their arithmetic
// is src/cpu_mx_ref.hpp's, bit for bit.
//
// Everything works on tiles: one block (32 values) of each of eight weight rows, 136 bytes, giving eight sums for each input
// row. The multiply-add of bytes (vpmaddubsw) wants one factor unsigned and has one port on Broadwell, eight of them a tile
// and input row: that is the floor, and the rest is arranged to stay off that port.
//   - The weights are looked up 12 too high (0 .. 24), so they are the unsigned factor whatever the input, -128 included. What
//     that adds, 12 times the input's sum, is known once a block of input (Aux) and comes off in one addition.
//     (Project Maya's MXFP4 kernels, https://github.com/mw00/project-maya, shift their table the same way. The idea is shared, no code is.)
//   - The sums stay in 16 bits, which wrap, until the last step: a 16-bit half of a sum, 16 products of at most 12 * 128, is at
//     most 24,576 once corrected, whatever wrapped on the way.

namespace mx {

// f(0), f(1) .. f(N - 1) written out, each index a constant: at -O2 the compiler leaves loops of four or eight as loops
template <class F, int... I> [[gnu::always_inline]] inline void written_out(std::integer_sequence<int, I...>, F&& f) { (f(std::integral_constant<int, I>{}), ...); }
template <int N, class F> [[gnu::always_inline]] inline void times(F&& f) { written_out(std::make_integer_sequence<int, N>{}, f); }

// What the kernels want to know beforehand of a block of 32 int8 values: -12 times the sum of those at j % 4 < 2 in the low 16
// bits, of the others in the high ones, as Tile::dot's two halves are split. prep_row makes it for the window rows, quant32 for h
struct Aux {
    int32_t off;
};
[[gnu::always_inline]] inline Aux aux_of(__m256i q) {
    const __m256i pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), q);
    __m128i s = _mm_add_epi16(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
    s = _mm_add_epi16(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi16(s, _mm_shuffle_epi32(s, 0xb1));
    return {_mm_cvtsi128_si32(_mm_mullo_epi16(s, _mm_set1_epi16(-12)))};
}

// up to MB_ENT_ROWS activation rows of a call: block k's 32 int8 values at q[t] + k * qs, its scale d[t][k], its a[t][k]
struct Rows {
    const int8_t* q[MB_ENT_ROWS];
    const float* d[MB_ENT_ROWS];
    const Aux* a[MB_ENT_ROWS];
    size_t qs = 32;
};

// The same E8M0 half-scales as ref::e8_half, including exponents 0 and 1: from 2 up (e - 1) << 23 is the larger of the two,
// below it the denormal (e + 1) << 21 is.
[[gnu::always_inline]] inline __m256 scales_of(__m128i bytes) {
    const __m256i e = _mm256_cvtepu8_epi32(bytes), one = _mm256_set1_epi32(1);
    return _mm256_castsi256_ps(_mm256_max_epi32(_mm256_slli_epi32(_mm256_sub_epi32(e, one), 23), _mm256_slli_epi32(_mm256_add_epi32(e, one), 21)));
}
[[gnu::always_inline]] inline __m256 packed_scales(const uint8_t* src) { return scales_of(_mm_loadl_epi64((const __m128i*) src)); }

// One tile, unpacked. Vector s holds at 32-bit place i, in both halves, four codes of row (i + s) % 4 (+ 4 in the upper half),
// those of values 4 i .. 4 i + 3: so every vector meets the input in its own order, and blends, which any port does, bring the
// rows together. Measured on an E5-2697 v4 (a shared one: the median of three runs), cycles a tile from the L2 at 1 / 4 / 8 rows:
// this 28 / 64 / 101; the codes transposed instead, one sum down the columns, 28 / 59 / 104; horizontal additions 24 / 62 / 112.
// So the three are level up to six rows, and this one is ahead where computing is all that counts.
struct Tile {
    __m256i lo[4], hi[4];   // the weights + 12 of values 0 .. 15, and of 16 .. 31
    __m256 scale;

    // plain: row i's block at w + i * rb
    template <bool PACKED> [[gnu::always_inline]] static inline Tile read(const uint8_t* w, size_t rb) {
        Tile T;
        __m256i c[4];   // rows i and i + 4
        if constexpr (PACKED) {
            T.scale = packed_scales(w);
            times<4>([&](auto i) __attribute__((always_inline)) { c[i] = _mm256_loadu_si256((const __m256i*) (w + 8 + i * 32)); });
        } else {
            uint64_t e = 0;
            times<8>([&](auto i) __attribute__((always_inline)) { e |= (uint64_t) w[i * rb] << (8 * i); });
            T.scale = scales_of(_mm_cvtsi64_si128((long long) e));
            times<4>([&](auto i) __attribute__((always_inline)) {
                c[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (w + i * rb + 1))),
                                               _mm_loadu_si128((const __m128i*) (w + (i + 4) * rb + 1)), 1);
            });
        }
        const __m256i a = _mm256_blend_epi32(c[0], c[1], 0xaa), b = _mm256_blend_epi32(c[2], c[3], 0xaa);
        const __m256i d = _mm256_blend_epi32(c[1], c[2], 0xaa), e = _mm256_blend_epi32(c[3], c[0], 0xaa);
        const __m256i v[4] = {_mm256_blend_epi32(a, b, 0xcc), _mm256_blend_epi32(d, e, 0xcc), _mm256_blend_epi32(b, a, 0xcc), _mm256_blend_epi32(e, d, 0xcc)};
        // ref::KV_MXFP4 + 12
        const __m256i table = _mm256_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0, 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
        const __m256i low = _mm256_set1_epi8(15);
        times<4>([&](auto s) __attribute__((always_inline)) {
            T.lo[s] = _mm256_shuffle_epi8(table, _mm256_and_si256(v[s], low));
            T.hi[s] = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(v[s], 4), low));
        });
        return T;
    }

    // the eight rows' exact sums against one block of input, as f32
    [[gnu::always_inline]] inline __m256 dot(const int8_t* q, int32_t off) const {
        const __m256i ql = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) q));
        const __m256i qh = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (q + 16)));
        __m256i p[4];
        times<4>([&](auto s) __attribute__((always_inline)) { p[s] = _mm256_add_epi16(_mm256_maddubs_epi16(lo[s], ql), _mm256_maddubs_epi16(hi[s], qh)); });
        // each row's part back to the row's place
        const __m256i even = _mm256_add_epi16(p[0], _mm256_shuffle_epi32(p[1], 0x93)), odd = _mm256_add_epi16(p[2], _mm256_shuffle_epi32(p[3], 0x93));
        const __m256i halves = _mm256_add_epi16(_mm256_add_epi16(even, _mm256_shuffle_epi32(odd, 0x4e)), _mm256_set1_epi32(off));
        return _mm256_cvtepi32_ps(_mm256_madd_epi16(halves, _mm256_set1_epi16(1)));
    }
};

// Prefetches go by address, a number: they run past the end of what they are ahead in, where C++ has no pointers
[[gnu::always_inline]] inline uintptr_t address(const uint8_t* p) { return reinterpret_cast<uintptr_t>(p); }
[[gnu::always_inline]] inline void ask(uintptr_t p) { _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0); }
// the three lines a tile can touch
[[gnu::always_inline]] inline void ask_tile(uintptr_t p) { ask(p), ask(p + 64), ask(p + 128); }
// The first `bytes` of a stream, that nobody was ahead to ask for: with many input rows a tile fills the core's window, and
// it would wait for them line by line. No more than a core has misses under way (10).
[[gnu::always_inline]] inline void ask_start(uintptr_t p, size_t bytes) {
    for (size_t at = 0; at < std::min<size_t>(bytes, 640); at += 64) ask(p + at);
}

// a q8_1 row's kb blocks (36 bytes each): their scales as f32, and their Aux
inline void prep_row(const uint8_t* x, int kb, float* d, Aux* a) {
    for (int k = 0; k < kb; ++k, x += 36) {
        uint16_t h;
        std::memcpy(&h, x, 2);
        d[k] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
        if ((h & 0x7fff) > 0x7c00) d[k] = ref::half_to_float(h);   // a NaN as it is: the instruction would quiet it
        a[k] = aux_of(_mm256_loadu_si256((const __m256i*) (x + 4)));
    }
}

template <int NT, bool PACKED>
void gate_up_rows(const uint8_t* w, size_t rb, int kb, const Rows& x, int t0, float* const* y, int pf, const uint8_t* next) {
    const int8_t* q[NT];
    const float* d[NT];
    const Aux* a[NT];
    __m256 acc[NT];
    times<NT>([&](auto t) __attribute__((always_inline)) { q[t] = x.q[t0 + t], d[t] = x.d[t0 + t], a[t] = x.a[t0 + t], acc[t] = _mm256_setzero_ps(); });
    // packed: one stream, 136 bytes a tile; plain: eight of 17 bytes a tile, rb apart
    constexpr size_t step = PACKED ? 136 : 17;
    const size_t len = (size_t) kb * step, qs = x.qs, ahead = (size_t) pf;
    if (PACKED && pf) ask_start(address(w), ahead);
    for (size_t k = 0, at = 0, qa = 0; k < (size_t) kb; ++k, at += step, qa += qs) {
        if (pf && (PACKED || k % 3 == 0)) {   // (plain: a line every third block covers a row, 51 bytes on)
            const size_t to = at + ahead;
            const uintptr_t p = to < len ? address(w) + to : address(next) + (to - len);
            if (to < len || next) {
                if constexpr (PACKED) ask_tile(p);
                else times<8>([&](auto i) __attribute__((always_inline)) { ask(p + i * rb); });
            }
        }
        const Tile T = Tile::read<PACKED>(w + at, rb);
        times<NT>([&](auto t) __attribute__((always_inline)) {
            acc[t] = _mm256_fmadd_ps(T.dot(q[t] + qa, a[t][k].off), _mm256_mul_ps(T.scale, _mm256_set1_ps(d[t][k])), acc[t]);
        });
    }
    times<NT>([&](auto t) __attribute__((always_inline)) { _mm256_store_ps(y[t], acc[t]); });
}

// gate / up: y[t][i] = weight row i . activation row t0 + t, for 8 weight rows of kb blocks and nt (1 .. 8) activation rows
// (src/cpu_mx_ref.hpp row_q81). packed: the arena's groups of eight, else row i begins at w + i * rb. pf:
// bytes ahead to prefetch, 0 for none; next: what the job reads after these rows, or null
inline void gate_up8(int nt, bool packed, const uint8_t* w, size_t rb, int kb, const Rows& x, int t0, float* const* y, int pf, const uint8_t* next) {
    using F = void (*)(const uint8_t*, size_t, int, const Rows&, int, float* const*, int, const uint8_t*);
    static constexpr F f[2][8] = {
        {gate_up_rows<1, false>, gate_up_rows<2, false>, gate_up_rows<3, false>, gate_up_rows<4, false>, gate_up_rows<5, false>, gate_up_rows<6, false>, gate_up_rows<7, false>, gate_up_rows<8, false>},
        {gate_up_rows<1, true>, gate_up_rows<2, true>, gate_up_rows<3, true>, gate_up_rows<4, true>, gate_up_rows<5, true>, gate_up_rows<6, true>, gate_up_rows<7, true>, gate_up_rows<8, true>}};
    f[packed][nt - 1](w, rb, kb, x, t0, y, pf, next);
}

// A block's rows lie together and the next block's far away: so block by block, the sums in out between them, and each weight
// line is read once and in order. Row by row would touch two lines of every block and come back for their neighbours.
template <int NT, bool PACKED>
void down_rows(const uint8_t* w0, size_t bs, int nb, int ng, const Rows& x, int t0, float* const* out, int pf) {
    float* o[NT];
    const size_t len = (size_t) ng * 136;
    times<NT>([&](auto t) __attribute__((always_inline)) { std::memset(o[t] = out[t], 0, (size_t) ng * 32); });
    // where the prefetch is: pf bytes on in the order of reading, which goes on from a block's end to the next one's start
    size_t ab = (size_t) pf / len, at = (size_t) pf % len;
    if (pf) ask_start(address(w0), std::min((size_t) pf, len));
    for (size_t b = 0; b < (size_t) nb; ++b) {
        const uint8_t* w = w0 + b * bs;
        alignas(32) int8_t q[NT][32];   // (here, not behind NT pointers: with eight rows those would be read again every tile)
        int32_t off[NT];
        float d[NT];
        times<NT>([&](auto t) __attribute__((always_inline)) {
            _mm256_store_si256((__m256i*) q[t], _mm256_loadu_si256((const __m256i*) (x.q[t0 + t] + b * x.qs)));
            off[t] = x.a[t0 + t][b].off, d[t] = x.d[t0 + t][b];
        });
        for (size_t g = 0; g < (size_t) ng; ++g) {
            if (pf && ab < (size_t) nb) {
                ask_tile(address(w0) + ab * bs + at);
                if ((at += 136) >= len) at -= len, ++ab;
            }
            const Tile T = Tile::read<PACKED>(w + g * 136, 17);
            times<NT>([&](auto t) __attribute__((always_inline)) {
                float* v = o[t] + g * 8;
                _mm256_store_ps(v, _mm256_fmadd_ps(T.dot(q[t], off[t]), _mm256_mul_ps(T.scale, _mm256_set1_ps(d[t])), _mm256_load_ps(v)));
            });
        }
    }
}

// down: out[t][n] for the 8 ng output rows of a band and nt (1 .. 8) activation rows: the sum over the part's nb blocks, in
// order, of row n's block b against activation row t0 + t's block b (src/cpu_mx_ref.hpp expert_part). Block b's rows are at
// w0 + b * bs, 17 bytes each (packed: 136 for each group of eight)
inline void down8(int nt, bool packed, const uint8_t* w0, size_t bs, int nb, int ng, const Rows& x, int t0, float* const* out, int pf) {
    using F = void (*)(const uint8_t*, size_t, int, int, const Rows&, int, float* const*, int);
    static constexpr F f[2][8] = {
        {down_rows<1, false>, down_rows<2, false>, down_rows<3, false>, down_rows<4, false>, down_rows<5, false>, down_rows<6, false>, down_rows<7, false>, down_rows<8, false>},
        {down_rows<1, true>, down_rows<2, true>, down_rows<3, true>, down_rows<4, true>, down_rows<5, true>, down_rows<6, true>, down_rows<7, true>, down_rows<8, true>}};
    f[packed][nt - 1](w0, bs, nb, ng, x, t0, out, pf);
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

// an h block over its scale dd = amax / 127, each value to the nearest whole number, halves away from zero
[[gnu::always_inline]] inline void divide(const __m256* v, float amax, __m256i* r, float& dd) {
    dd = amax / 127.0f;
    const __m256 by = _mm256_set1_ps(dd), sign = _mm256_set1_ps(-0.0f);
    times<4>([&](auto i) __attribute__((always_inline)) {
        // Add the largest f32 below a half and cut off (a half itself would lift 0.49999997 to 1). No quotient is past 127.01:
        // |h| <= amax, and dd is never 0 here. Infinity by infinity is a NaN, and a NaN reads as 0
        __m256 x = _mm256_div_ps(v[i], by);
        x = _mm256_and_ps(x, _mm256_cmp_ps(x, x, _CMP_ORD_Q));
        r[i] = _mm256_cvttps_epi32(_mm256_add_ps(x, _mm256_or_ps(_mm256_and_ps(x, sign), _mm256_set1_ps(0x1.fffffep-2f))));
    });
}

// one h block (32 f32) as int8 values, the f32 scale and its Aux (src/cpu_mx_ref.hpp quant_h)
inline void quant32(const float* h, int8_t* q, float* d, Aux* a) {
    const __m256 v[4] = {_mm256_loadu_ps(h), _mm256_loadu_ps(h + 8), _mm256_loadu_ps(h + 16), _mm256_loadu_ps(h + 24)};
    const __m256 sign = _mm256_set1_ps(-0.0f);
    // (vmaxps gives its second operand when either is a NaN: so a NaN loses to what was there)
    __m256 m = _mm256_setzero_ps();
    times<4>([&](auto i) __attribute__((always_inline)) { m = _mm256_max_ps(_mm256_andnot_ps(sign, v[i]), m); });
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
    const float amax = _mm_cvtss_f32(m4);
    if (!(amax >= ref::H_AMAX_MIN)) {
        std::memset(q, 0, 32);
        *d = 0.0f;
        a->off = 0;
        return;
    }
    __m256i r[4];
    float dd;
    if (amax >= 0x1p-110f) {
        divide(v, amax, r, dd);
    } else {
        // Below about 2^-119 the scale is denormal, as may be a value that counts beside it, and a thread that flushes those
        // would get other bits. (From 2^-110 up a denormal value is less than 2^-9 of a step: 0 either way.) The compiler does
        // not know that arithmetic depends on the register: the empty asm statements keep it between the two writes
        __m256 u[4] = {v[0], v[1], v[2], v[3]};
        float top = amax;
        const unsigned csr = _mm_getcsr();
        _mm_setcsr(0x1f80);
        asm volatile("" : "+x"(u[0]), "+x"(u[1]), "+x"(u[2]), "+x"(u[3]), "+x"(top));
        divide(u, top, r, dd);
        asm volatile("" : "+x"(r[0]), "+x"(r[1]), "+x"(r[2]), "+x"(r[3]), "+x"(dd));
        _mm_setcsr(csr);
    }
    const __m256i bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]), _mm256_packs_epi32(r[2], r[3])),
                                                      _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256((__m256i*) q, bytes);
    *d = dd;
    *a = aux_of(bytes);
}

}  // namespace mx
