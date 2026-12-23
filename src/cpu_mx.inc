// src/cpu_mx.inc - the CPU expert pool's kernels, included once by src/cpu_pool.cpp after <immintrin.h>. Their arithmetic
// is src/cpu_mx_ref.hpp's, bit for bit.
//
// TO BE WRITTEN: Aux, prep_row, gate_up8, down8 and quant32. Each throws until it is. SPEC.md says what they must do.

namespace mx {

// f(0), f(1) .. f(N - 1) written out, each index a constant: at -O2 the compiler leaves loops of four or eight as loops
template <class F, int... I> [[gnu::always_inline]] inline void written_out(std::integer_sequence<int, I...>, F&& f) { (f(std::integral_constant<int, I>{}), ...); }
template <int N, class F> [[gnu::always_inline]] inline void times(F&& f) { written_out(std::make_integer_sequence<int, N>{}, f); }

[[noreturn]] inline void not_written(const char* what) { throw std::logic_error(std::string("cpu pool: ") + what + " is not written yet"); }

// What the kernels want to know beforehand of a block of 32 int8 values: theirs to define, and to leave empty. prep_row makes
// it for the window rows, quant32 for h
struct Aux {};

// up to MB_ENT_ROWS activation rows of a call: block k's 32 int8 values at q[t] + k * qs, its scale d[t][k], its a[t][k]
struct Rows {
    const int8_t* q[MB_ENT_ROWS];
    const float* d[MB_ENT_ROWS];
    const Aux* a[MB_ENT_ROWS];
    size_t qs = 32;
};

// The same E8M0 half-scales as ref::e8_half, including exponents 0 and 1.
[[gnu::always_inline]] inline __m256 packed_scales(const uint8_t* src) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) src));
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i tiny = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    const __m256i subnormal = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, tiny, subnormal));
}

// a q8_1 row's kb blocks (36 bytes each): their scales as f32, and their Aux
inline void prep_row(const uint8_t* x, int kb, float* d, Aux* a) {
    (void) x, (void) kb, (void) d, (void) a;
    not_written("prep_row");
}

// gate / up: y[t][i] = weight row i . activation row t0 + t, for 8 weight rows of kb blocks and nt (1 .. 8) activation rows
// (src/cpu_mx_ref.hpp row_q81). packed: the arena's groups of eight, else row i begins at w + i * rb. pf, next: SPEC.md
inline void gate_up8(int nt, bool packed, const uint8_t* w, size_t rb, int kb, const Rows& x, int t0, float* const* y, int pf, const uint8_t* next) {
    (void) nt, (void) packed, (void) w, (void) rb, (void) kb, (void) x, (void) t0, (void) y, (void) pf, (void) next;
    not_written("gate_up8");
}

// down: out[t][n] for the 8 ng output rows of a band and nt (1 .. 8) activation rows: the sum over the part's nb blocks, in
// order, of row n's block b against activation row t0 + t's block b (src/cpu_mx_ref.hpp expert_part). Block b's rows are at
// w0 + b * bs, 17 bytes each (packed: 136 for each group of eight)
inline void down8(int nt, bool packed, const uint8_t* w0, size_t bs, int nb, int ng, const Rows& x, int t0, float* const* out, int pf) {
    (void) nt, (void) packed, (void) w0, (void) bs, (void) nb, (void) ng, (void) x, (void) t0, (void) out, (void) pf;
    not_written("down8");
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

// one h block (32 f32) as int8 values, the f32 scale and its Aux (src/cpu_mx_ref.hpp quant_h)
inline void quant32(const float* h, int8_t* q, float* d, Aux* a) {
    (void) h, (void) q, (void) d, (void) a;
    not_written("quant32");
}

}  // namespace mx
