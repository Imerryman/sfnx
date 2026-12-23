// src/cpu_iq.inc - the CPU expert pool's AVX2 kernels for experts in i-quants (src/iq_units.hpp: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S),
// included once by src/cpu_pool.cpp after cpu_mx.inc, whose activation and quantized h serve them too. Their arithmetic is
// src/cpu_iq_ref.hpp's, bit for bit.
//
// A STEP is a row-unit of each of eight rows: 64 bytes of A and what the kind keeps in R. A 32-bit lane is a row throughout: vector e (0 .. 7)
// has values 4 e .. 4 e + 3 of the rows and meets these four activations in every lane, so a row's sum never leaves its lane.
//
// The grids come by vpgatherdd, eight entries in about 7 cycles on Broadwell (loads by index from general registers, three ways of them: 8 to 9).
// IQ2's entries are kept as eight 4-bit codes, so that one gather brings two vectors, and a code takes its sign by xor (IQ2_CODE). IQ3's are
// four bytes, and their signs go to the activations (vpsignb) or, from three rows on, to the weights once.
//
// vpmaddubsw wants one side unsigned: the weights + 43 (IQ2, one or two rows; what that adds is taken off, Rows::c), IQ3's grid values, or for more
// rows the activations + 128 (what that adds depends on the weights alone: Step::k). The 16-bit sums are then exact for activations of
// -127 .. 127, and as many products are added in 16 bits as the grids' largest pairs allow before vpmaddwd widens them and multiplies by 2 s + 1:
//   IQ2      three, 3 x 86 x 127 = 32766;   IQ3_XXS  four of its grid halved, 4 x 57 x 127 = 28956;   IQ3_S  all eight, 8 x 30 x 127 = 30480

namespace iqk {

using iq::Kind;
using mx::times;
using V = __m256i;
#define IQ_FN [[gnu::always_inline]] inline
#define IQ_EACH [&](auto I_) __attribute__((always_inline))
#define IQ_OF [&](auto E_) __attribute__((always_inline))

// ---------------------------------------------------------------- the grids
// What a 4-bit code of IQ2's stands for. For every bit b and every value v there is a code c with v whose neighbour c ^ (1 << b) has -v
// (found by search). An entry's byte b holds two codes made for bit b, and bits b and b + 4 of a sign byte are the signs of just these two:
// the sign byte in every byte of the lane, masked to 0x11 << b, sets them by one xor.
constexpr int8_t IQ2_CODE[16] = {-8, -43, 8, -8, 8, -25, -25, 25, -43, 43, -25, 8, 43, 43, 25, -43};
constexpr int iq2_code(int v, int b) {   // (16: there is none)
    for (int c = 0; c < 16; ++c)
        if (IQ2_CODE[c] == v && IQ2_CODE[c ^ (1 << b)] == -v) return c;
    return 16;
}
constexpr bool iq2_codes() {
    for (int b = 0; b < 4; ++b)
        for (int v : {8, 25, 43})
            if (iq2_code(v, b) == 16) return false;
    return true;
}
static_assert(iq2_codes(), "IQ2_CODE lacks a pair");

struct alignas(4096) Grids {
    int32_t xxs2[256], xs2[512], s2[1024];   // value j's code in byte j % 4, in its upper half from j = 4 on
    int32_t xxs3[256], s3[512];              // four bytes; IQ3_XXS's halved, as they are all even
    explicit Grids(const iq::Tabs& t) {
        const auto codes = [](uint64_t entry) {
            uint32_t c = 0;
            for (int j = 0; j < 8; ++j) {
                const int one = iq2_code((int) (entry >> 8 * j & 255), j % 4);
                if (one == 16) throw std::runtime_error("cpu pool: a value in ggml's IQ2 grids that is not 8, 25 or 43");
                c |= (uint32_t) one << (8 * (j % 4) + 4 * (j / 4));
            }
            return (int32_t) c;
        };
        for (int i = 0; i < 256; ++i) xxs2[i] = codes(t.iq2xxs[i]);
        for (int i = 0; i < 512; ++i) xs2[i] = codes(t.iq2xs[i]);
        for (int i = 0; i < 1024; ++i) s2[i] = codes(t.iq2s[i]);
        for (int i = 0; i < 256; ++i) {
            if (t.iq3xxs[i] & 0x01010101u) throw std::runtime_error("cpu pool: an odd value in ggml's IQ3_XXS grid");
            xxs3[i] = (int32_t) (t.iq3xxs[i] >> 1);
        }
        for (int i = 0; i < 512; ++i) s3[i] = (int32_t) t.iq3s[i];
    }
    template <Kind K> const int32_t* of() const {
        return K == Kind::IQ2_XXS ? xxs2 : K == Kind::IQ2_XS ? xs2 : K == Kind::IQ2_S ? s2 : K == Kind::IQ3_XXS ? xxs3 : s3;
    }
};

// ---------------------------------------------------------------- small things
IQ_FN V lanes(uint32_t x) { return _mm256_set1_epi32((int) x); }
IQ_FN V words(int x) { return _mm256_set1_epi16((short) x); }
IQ_FN V load16(const void* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) p)); }   // in both halves
IQ_FN V four(const void* p) { return _mm256_castps_si256(_mm256_broadcast_ss((const float*) p)); }            // 4 bytes in every lane

// a vpshufb pattern: byte i takes byte at(i) of its own 16 (-1: zero)
struct alignas(32) Pick {
    int8_t at[32] = {};
};
template <class F> constexpr Pick picks(F at) {
    Pick p;
    for (int i = 0; i < 32; ++i) p.at[i] = (int8_t) at(i);
    return p;
}
IQ_FN V pick(V x, const Pick& p) { return _mm256_shuffle_epi8(x, _mm256_load_si256((const V*) p.at)); }
template <int b> IQ_FN V byte_of(V x) {   // byte b of every lane as a number
    if constexpr (b == 0) return _mm256_and_si256(x, lanes(255));
    else if constexpr (b == 3) return _mm256_srli_epi32(x, 24);
    else {
        static constexpr Pick p = picks([](int i) { return i % 4 ? -1 : i % 16 + b; });
        return pick(x, p);
    }
}

// ---------------------------------------------------------------- a step's fields
// four fields of seven sign bits at bits 0, 7, 14 and 21 of a lane, each to a byte of its own
IQ_FN V sevens(V x) {
    const V t = _mm256_blend_epi16(x, _mm256_slli_epi32(x, 2), 0xaa);   // two of them in each word, at bits 0 and 7
    return _mm256_or_si256(_mm256_and_si256(t, lanes(0x007f007f)), _mm256_and_si256(_mm256_add_epi16(t, t), lanes(0x7f007f00)));
}
// the eighth sign of each such byte, in its bit 7: the one that makes their number even (ggml's ksigns_iq2xs)
IQ_FN V eighth(V f) {
    static constexpr Pick odd = picks([](int i) { return (i ^ i >> 1 ^ i >> 2 ^ i >> 3) & 1 ? -128 : 0; });
    const V n = _mm256_and_si256(_mm256_xor_si256(f, _mm256_srli_epi16(f, 4)), _mm256_set1_epi8(15));
    return _mm256_or_si256(f, _mm256_shuffle_epi8(_mm256_load_si256((const V*) odd.at), n));
}

template <Kind K> struct Fields8 {
    static constexpr bool TWO = K == Kind::IQ2_XS || K == Kind::IQ2_S;   // scales a row-unit
    V lo, hi;   // the rows' bytes 0 .. 3 and 4 .. 7 of A
    V r;        // where the scales are (and the grid indices' upper bits)
    V sb;       // a sign byte for every eight values
    IQ_FN Fields8(const uint8_t* a, const uint8_t* rest) {
        const auto rows = [&](int at) __attribute__((always_inline)) {   // rows 2 at / 16, + 1 and + 4, + 5
            return _mm256_castsi256_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (a + at))), _mm_loadu_si128((const __m128i*) (a + at + 32)), 1));
        };
        const __m256 x = rows(0), y = rows(16);
        lo = _mm256_castps_si256(_mm256_shuffle_ps(x, y, 0x88)), hi = _mm256_castps_si256(_mm256_shuffle_ps(x, y, 0xdd));
        if constexpr (K == Kind::IQ2_XXS) r = hi, sb = eighth(sevens(hi));
        if constexpr (K == Kind::IQ2_XS) {
            r = _mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*) rest));
            sb = eighth(_mm256_packus_epi16(_mm256_srli_epi16(lo, 9), _mm256_srli_epi16(hi, 9)));   // (rows' bytes 0, 1 first, then their 2, 3)
        }
        if constexpr (K == Kind::IQ2_S) r = load16(rest), sb = hi;
        if constexpr (K == Kind::IQ3_XXS) r = _mm256_loadu_si256((const V*) rest), sb = eighth(sevens(r));
        if constexpr (K == Kind::IQ3_S) r = load16(rest + 32), sb = _mm256_loadu_si256((const V*) rest);
    }
    // sign byte i in all four bytes of its row's lane
    template <int i> IQ_FN V signs() const {
        static constexpr Pick p = picks([](int j) { const int row = j % 16 / 4; return K != Kind::IQ2_XS ? 4 * row + i : 8 * (i / 2) + 2 * row + i % 2; });
        return pick(sb, p);
    }
    // two grid indices as a lane's words, where the file has their upper bits elsewhere: 2 j and 2 j + 1
    template <int j> IQ_FN V two() const {
        static_assert(K == Kind::IQ2_S || K == Kind::IQ3_S);
        constexpr int bits = K == Kind::IQ2_S ? 2 : 1;   // of an index's, at bit bits * its number of the row's byte 2 r
        static constexpr Pick low = picks([](int i) { return i % 2 ? -1 : 4 * (i % 16 / 4) + 2 * (j % 2) + i % 4 / 2; });
        static constexpr Pick up = picks([](int i) { return i % 2 ? -1 : 2 * (i / 4); });
        const V u = _mm256_mullo_epi16(pick(r, up), lanes((256u >> 2 * j * bits) | (256u >> (2 * j + 1) * bits) << 16));
        return _mm256_or_si256(pick(j < 2 ? lo : hi, low), _mm256_and_si256(u, words(bits == 2 ? 0x300 : 0x100)));
    }
    // the grid's entries i for the eight rows
    template <int i> IQ_FN V entry(const int32_t* grid) const {
        V at;
        if constexpr (K == Kind::IQ2_XXS) at = byte_of<i>(lo);
        else if constexpr (K == Kind::IQ3_XXS) at = byte_of<i % 4>(i < 4 ? lo : hi);
        else if constexpr (K == Kind::IQ2_XS) at = _mm256_and_si256(i % 2 ? _mm256_srli_epi32(i < 2 ? lo : hi, 16) : i < 2 ? lo : hi, lanes(511));
        else at = i % 2 ? _mm256_srli_epi32(two<i / 2>(), 16) : _mm256_and_si256(two<i / 2>(), lanes(0xffff));
        return _mm256_i32gather_epi32((const int*) grid, at, 4);
    }
    // vpmaddwd's other side: 2 s + 1 of a half's scale in both words of its row's lane, twice that for IQ3_XXS's halved grid
    template <int half> IQ_FN V scale() const {
        if constexpr (K == Kind::IQ2_XXS || K == Kind::IQ3_XXS) {   // in the four top bits of a lane
            static constexpr Pick top = picks([](int i) { return i % 2 ? -1 : i % 16 / 4 * 4 + 3; });
            const V t = pick(r, top);
            if constexpr (K == Kind::IQ2_XXS) return _mm256_or_si256(_mm256_srli_epi16(t, 3), words(1));
            else return _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(t, 2), words(0x3c)), words(2));
        } else {   // a byte a row: IQ2_XS's byte r, the others' 2 r + 1
            static constexpr Pick own = picks([](int i) { return i % 2 ? -1 : K == Kind::IQ2_XS ? i / 4 : (2 * (i / 4) + 1) % 16; });
            const V t = pick(r, own);
            if constexpr (K == Kind::IQ3_S) return _mm256_or_si256(_mm256_add_epi16(t, t), words(1));
            else return _mm256_or_si256(_mm256_and_si256(half ? _mm256_srli_epi16(t, 3) : _mm256_add_epi16(t, t), words(0x1e)), words(1));
        }
    }
};

// the vectors whose products share a 16-bit sum: group g has e = first(g) .. first(g + 1) - 1
template <Kind K> struct Groups {
    static constexpr int N = K == Kind::IQ2_XXS ? 3 : iq::grid8(K) ? 4 : K == Kind::IQ3_XXS ? 2 : 1;
    static constexpr int first(int g) { return g >= N ? 8 : K == Kind::IQ2_XXS ? 3 * g : 8 / N * g; }
    static constexpr int of(int e) {
        int g = 0;
        while (first(g + 1) <= e) ++g;
        return g;
    }
    static constexpr int half(int g) { return Fields8<K>::TWO ? g / 2 : 0; }   // whose scale it takes
};

// IQ3: what vpsignb takes: below zero where a value is negative and never zero, from the row's sign byte in all four bytes. upper: its bits 4 .. 7
template <bool upper> IQ_FN V control(V s) {
    return _mm256_add_epi8(_mm256_and_si256(s, lanes(upper ? 0x80402010u : 0x08040201u)), lanes(upper ? 0x01406070u : 0x787c7e7fu));
}
// IQ2: an entry's eight codes with their signs
template <int i, Kind K> IQ_FN V signed_codes(const Fields8<K>& f, const int32_t* grid) {
    return _mm256_xor_si256(f.template entry<i>(grid), _mm256_and_si256(f.template signs<i>(), lanes(0x88442211u)));
}
IQ_FN V low_codes(V c) { return _mm256_and_si256(c, _mm256_set1_epi8(15)); }
IQ_FN V high_codes(V c) { return _mm256_and_si256(_mm256_srli_epi16(c, 4), _mm256_set1_epi8(15)); }
template <int bias> IQ_FN V values_of(V codes) {
    static constexpr Pick v = picks([](int i) { return IQ2_CODE[i % 16] + bias; });
    return _mm256_shuffle_epi8(_mm256_load_si256((const V*) v.at), codes);
}

// ---------------------------------------------------------------- a step against one or two rows of activations
// its sums, one a lane, in u[t] for row t; nothing of the step is stored. x(t, e): row t's activations 4 e .. 4 e + 3 in every lane; c(t, g): 43
// times its activations of group g (IQ2)
template <Kind K, int NT, class X, class C> IQ_FN void few(const int32_t* grid, const uint8_t* a, const uint8_t* rest, X&& x, C&& c, V* u) {
    using G = Groups<K>;
    const Fields8<K> f(a, rest);
    V p[NT][G::N];
    const auto add = [&](auto E_, auto&& product) __attribute__((always_inline)) {   // product(t): vector e's with row t
        constexpr int e = E_, g = G::of(e);
        times<NT>(IQ_EACH {
            constexpr int t = I_;
            if constexpr (e == G::first(g)) p[t][g] = product(I_);
            else p[t][g] = _mm256_add_epi16(p[t][g], product(I_));
        });
    };
    times<4>(IQ_EACH {
        constexpr int i = I_;
        constexpr std::integral_constant<int, 2 * i> e0{};
        constexpr std::integral_constant<int, 2 * i + 1> e1{};
        if constexpr (iq::grid8(K)) {
            const V w = signed_codes<i>(f, grid), w0 = values_of<43>(low_codes(w)), w1 = values_of<43>(high_codes(w));
            add(e0, [&](auto T_) __attribute__((always_inline)) { return _mm256_maddubs_epi16(w0, x(T_, e0)); });
            add(e1, [&](auto T_) __attribute__((always_inline)) { return _mm256_maddubs_epi16(w1, x(T_, e1)); });
        } else {
            const V s = f.template signs<i>();
            const V w0 = f.template entry<2 * i>(grid), s0 = control<false>(s);
            add(e0, [&](auto T_) __attribute__((always_inline)) { return _mm256_maddubs_epi16(w0, _mm256_sign_epi8(x(T_, e0), s0)); });
            const V w1 = f.template entry<2 * i + 1>(grid), s1 = control<true>(s);
            add(e1, [&](auto T_) __attribute__((always_inline)) { return _mm256_maddubs_epi16(w1, _mm256_sign_epi8(x(T_, e1), s1)); });
        }
    });
    const V s0 = f.template scale<0>(), s1 = f.template scale<1>();
    times<NT>([&](auto T_) __attribute__((always_inline)) {
        constexpr int t = T_;
        times<G::N>(IQ_EACH {
            constexpr int g = I_;
            V q = p[t][g];
            if constexpr (iq::grid8(K)) q = _mm256_sub_epi16(q, c(T_, I_));
            const V wide = _mm256_madd_epi16(q, G::half(g) ? s1 : s0);
            u[t] = g ? _mm256_add_epi32(u[t], wide) : wide;
        });
    });
}

// ---------------------------------------------------------------- several rows: a step decoded once
struct alignas(32) Step {
    V w[8];   // the signed weights (IQ3_XXS's halved)
    V k[4];   // 128 times those of each group, as the 16-bit sums have them
    V s[2];   // vpmaddwd's other side, by half
};
template <Kind K> IQ_FN void decode(const int32_t* grid, const uint8_t* a, const uint8_t* rest, Step& S) {
    using G = Groups<K>;
    const Fields8<K> f(a, rest);
    V sum[G::N], third[G::N];   // the weights of a group added as bytes: all of them but the third of IQ2_XXS's threes, which could pass 127
    const auto put = [&](auto E_, V w) __attribute__((always_inline)) {
        constexpr int e = E_, g = G::of(e), n = e - G::first(g);
        S.w[e] = w;
        if constexpr (n == 0) sum[g] = w;
        else if constexpr (K == Kind::IQ2_XXS && n == 2) third[g] = w;
        else sum[g] = _mm256_add_epi8(sum[g], w);
    };
    times<4>(IQ_EACH {
        constexpr int i = I_;
        constexpr std::integral_constant<int, 2 * i> e0{};
        constexpr std::integral_constant<int, 2 * i + 1> e1{};
        if constexpr (iq::grid8(K)) {
            const V w = signed_codes<i>(f, grid);
            put(e0, values_of<0>(low_codes(w)));
            put(e1, values_of<0>(high_codes(w)));
        } else {
            const V s = f.template signs<i>();
            put(e0, _mm256_sign_epi8(f.template entry<2 * i>(grid), control<false>(s)));
            put(e1, _mm256_sign_epi8(f.template entry<2 * i + 1>(grid), control<true>(s)));
        }
    });
    const V bias = _mm256_set1_epi8(-128);   // (unsigned: 128)
    times<G::N>(IQ_EACH {
        constexpr int g = I_;
        V k = _mm256_maddubs_epi16(bias, sum[g]);
        if constexpr (K == Kind::IQ2_XXS && G::first(g + 1) - G::first(g) == 3) k = _mm256_add_epi16(k, _mm256_maddubs_epi16(bias, third[g]));
        S.k[g] = k;
    });
    S.s[0] = f.template scale<0>();
    if constexpr (Fields8<K>::TWO) S.s[1] = f.template scale<1>();
}
// the eight rows' sums with a row of activations; x(e): its values 4 e .. 4 e + 3 plus 128, unsigned, in every lane
template <Kind K, class X> IQ_FN V sums(const Step& S, X&& x) {
    using G = Groups<K>;
    V u = _mm256_setzero_si256();
    times<G::N>(IQ_EACH {
        constexpr int g = I_, from = G::first(g);
        V p = _mm256_maddubs_epi16(x(std::integral_constant<int, from>{}), S.w[from]);
        times<G::first(g + 1) - from - 1>([&](auto N_) __attribute__((always_inline)) {
            constexpr int e = from + 1 + N_;
            p = _mm256_add_epi16(p, _mm256_maddubs_epi16(x(std::integral_constant<int, e>{}), S.w[e]));
        });
        const V wide = _mm256_madd_epi16(_mm256_sub_epi16(p, S.k[g]), S.s[G::half(g)]);
        u = g ? _mm256_add_epi32(u, wide) : wide;
    });
    return u;
}

// ---------------------------------------------------------------- activations
// a call's rows, blocks of 32 values one after another, none below -127: q as they are, u + 128, d the blocks' scales; c, for IQ2's gate or up:
// four lanes a block, 43 times what each group of products has of the activations. Up to FEW rows at once are taken as q (and c), more as u
constexpr int FEW = 2;
struct Rows {
    const int8_t* q[MB_ENT_ROWS];
    const uint8_t* u[MB_ENT_ROWS];
    const int32_t* c[MB_ENT_ROWS];
    const float* d[MB_ENT_ROWS];
};
IQ_FN V no_128(V q) { return _mm256_max_epi8(q, _mm256_set1_epi8(-127)); }
template <Kind K> IQ_FN __m128i excess(V q) {   // Rows::c of a block
    const V m = _mm256_maddubs_epi16(_mm256_set1_epi8(43), q);   // lane e: vector e's
    if constexpr (Groups<K>::N == 3) {
        const auto of = [&](int a, int b, int c) __attribute__((always_inline)) { return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(m, _mm256_setr_epi32(a, b, c, 0, 0, 0, 0, 0))); };
        return _mm_add_epi16(_mm_add_epi16(of(0, 3, 6), of(1, 4, 7)), _mm_blend_epi32(of(2, 5, 0), _mm_setzero_si128(), 0b0100));
    }
    const V two = _mm256_add_epi16(m, _mm256_srli_epi64(m, 32));
    return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(two, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0)));
}
// a q8_1 row of kb blocks as the kernels take it. few, many: whether calls of up to FEW rows will read it, and calls of more
template <Kind K> void prep_row(const uint8_t* x, int kb, bool few, bool many, int8_t* q, uint8_t* u, int32_t* c, float* d) {
    for (int k = 0; k < kb; ++k) {
        const uint8_t* blk = x + (size_t) k * 36;
        uint16_t h;
        std::memcpy(&h, blk, 2);
        d[k] = _cvtsh_ss(h);
        const V v = no_128(_mm256_loadu_si256((const V*) (blk + 4)));
        if (few) _mm256_storeu_si256((V*) (q + (size_t) k * 32), v);
        if (many) _mm256_storeu_si256((V*) (u + (size_t) k * 32), _mm256_xor_si256(v, _mm256_set1_epi8(-128)));
        if constexpr (iq::grid8(K))
            if (few) _mm_storeu_si128((__m128i*) (c + (size_t) k * 4), excess<K>(v));
    }
}

IQ_FN __m256 scales_of(Kind k, const uint8_t* d) { return _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) d)), _mm256_set1_ps(iq::step(k))); }
IQ_FN void ask(const uint8_t* p) { _mm_prefetch((const char*) p, _MM_HINT_T0); }

// ---------------------------------------------------------------- gate / up
// y[t][i] = row i . activation row t for the eight rows of a band of `cols` columns (src/cpu_iq_ref.hpp iq_row_q81), n rows of activations.
// pf: so many bytes of A ahead of the step its weights are asked for, in whole blocks of 256 columns, R's and D's as far ahead in steps; past
// the band's end in `next`, the band that is read after it (null: nothing it knows of)
template <Kind K> void rows8(const Grids& T, const uint8_t* band, int cols, const Rows& x, int n, float* const* y, int pf, const uint8_t* next) {
    constexpr int RB = iq::rest_bytes(K), S = 8;
    const int32_t* grid = T.of<K>();
    const int nb = cols / iq::BLOCK, far = (pf + 511) / 512;
    const size_t at_r = (size_t) nb * S * iq::A_BYTES, at_d = at_r + (size_t) nb * S * RB;
    const auto ahead = [&](int b) {   // where block b + far begins, as a place in this band or the next; its D's are asked for here
        const int to = b + far;
        const uint8_t* w = to < nb ? band : next && to < 2 * nb ? next : nullptr;
        struct { const uint8_t *a, *r; } p{band + (size_t) b * S * iq::A_BYTES, band + at_r + (size_t) b * S * RB};   // (nothing: its own, which are there)
        if (w && far) {
            const size_t k = (size_t) (to < nb ? to : to - nb);
            p = {w + k * S * iq::A_BYTES, w + at_r + k * S * RB};
            ask(w + at_d + k * iq::D_BYTES);
        }
        return p;
    };
    const auto in_registers = [&](auto T_) __attribute__((always_inline)) {
        constexpr int NT = T_;
        const uint8_t *a = band, *r = band + at_r;
        __m256 acc[NT];
        times<NT>(IQ_EACH { acc[I_] = _mm256_setzero_ps(); });
        for (int b = 0, k = 0; b < nb; ++b) {
            const __m256 D = scales_of(K, band + at_d + (size_t) b * iq::D_BYTES);
            auto to = ahead(b);
            for (int s = 0; s < S; s += 2, k += 2, a += 2 * iq::A_BYTES, r += 2 * RB, to.a += 2 * iq::A_BYTES, to.r += 2 * RB) {
                if constexpr (RB > 0) ask(to.r);
                if constexpr (RB > 32) ask(to.r + 64);
                times<2>([&](auto J_) __attribute__((always_inline)) {   // (two steps, as moving the pointers costs seven ops)
                    constexpr int j = J_;
                    ask(to.a + j * iq::A_BYTES);
                    V u[NT];
                    few<K, NT>(grid, a + j * iq::A_BYTES, r + j * RB, [&](auto t, auto e) __attribute__((always_inline)) { return four(x.q[t] + 32 * (size_t) k + 32 * j + 4 * e); },
                               [&](auto t, auto g) __attribute__((always_inline)) { return four(x.c[t] + 4 * (size_t) k + 4 * j + g); }, u);
                    times<NT>(IQ_EACH { acc[I_] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(u[I_]), _mm256_mul_ps(D, _mm256_broadcast_ss(x.d[I_] + k + j)), acc[I_]); });
                });
            }
        }
        times<NT>(IQ_EACH { _mm256_storeu_ps(y[I_], acc[I_]); });
    };
    static_assert(FEW == 2);
    if (n == 1) return in_registers(std::integral_constant<int, 1>{});
    if (n == 2) return in_registers(std::integral_constant<int, 2>{});
    __m256 acc[MB_ENT_ROWS];
    for (int t = 0; t < n; ++t) acc[t] = _mm256_setzero_ps();
    Step st[S];
    for (int b = 0; b < nb; ++b) {
        const uint8_t *a = band + (size_t) b * S * iq::A_BYTES, *r = band + at_r + (size_t) b * S * RB;
        const auto to = ahead(b);
        for (int s = 0; s < S; ++s) {
            ask(to.a + (size_t) s * iq::A_BYTES);
            if constexpr (RB > 0) ask(to.r + (size_t) s * RB);
            decode<K>(grid, a + (size_t) s * iq::A_BYTES, r + (size_t) s * RB, st[s]);
        }
        const __m256 D = scales_of(K, band + at_d + (size_t) b * iq::D_BYTES);
        for (int t = 0; t < n; ++t) {
            const uint8_t* u = x.u[t] + (size_t) b * iq::BLOCK;
            const float* e = x.d[t] + (size_t) b * S;
            const Step* w = st;
            asm volatile("" : "+r"(w) : : "memory");   // (seen through, the block's 88 vectors are loaded before this loop and copied, as no register is left)
            __m256 sum = acc[t];
            times<S>(IQ_EACH {
                constexpr int s = I_;
                const V v = sums<K>(w[s], IQ_OF { return four(u + 32 * s + 4 * E_); });
                sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_mul_ps(D, _mm256_broadcast_ss(e + s)), sum);
            });
            acc[t] = sum;
        }
    }
    for (int t = 0; t < n; ++t) _mm256_storeu_ps(y[t], acc[t]);
}

// ---------------------------------------------------------------- down
// Where a band's eights lie: a, r and d those of its first eight in the part's first FF block (D-block); as many bytes on in the next
struct Down {
    const uint8_t *a = nullptr, *r = nullptr, *d = nullptr;
    size_t block = 0, dblock = 0;
    int fb0 = 0;   // the part's first FF block, of all the expert's: its D-blocks change where that number is one of eight
};
// out[t][i] for the 8 ng rows of a band, FF block after FF block over the part's nb (src/cpu_iq_ref.hpp iq_expert_part), n rows of activations
// (x.q and x.d alone). pf > 0: the next FF block's weights are asked for while this one's are summed. there(b) returns once block b's activations
// are in x: its rows may still be computed when this begins
template <Kind K, class There> IQ_FN void band8_of(const Grids& T, const Down& w, int nb, int ng, const Rows& x, int n, float* const* out, int pf, There&& there) {
    constexpr int RB = iq::rest_bytes(K), S = 8;
    const int32_t* grid = T.of<K>();
    for (int t = 0; t < n; ++t)
        for (int g = 0; g < ng; ++g) _mm256_storeu_ps(out[t] + (size_t) g * 8, _mm256_setzero_ps());
    const uint8_t* d = w.d;
    for (int b = 0; b < nb; ++b) {
        if (b && (w.fb0 + b) % 8 == 0) d += w.dblock;
        const uint8_t *a = w.a + (size_t) b * w.block, *r = w.r + (size_t) b * w.block;
        const size_t on = pf > 0 && b + 1 < nb ? w.block : 0;
        if (on && (w.fb0 + b + 1) % 8 == 0)
            for (int g = 0; g < ng; g += 4) ask(d + w.dblock + (size_t) g * iq::D_BYTES);
        there(b);
        const auto in_registers = [&](auto T_) __attribute__((always_inline)) {
            constexpr int NT = T_;
            V xs[NT][8], cs[NT][4];   // the FF block's activations are the same for every eight rows
            for (int t = 0; t < NT; ++t) {
                const V q = no_128(_mm256_loadu_si256((const V*) (x.q[t] + (size_t) b * 32)));
                alignas(32) int32_t v[8];
                _mm256_store_si256((V*) v, q);
                for (int e = 0; e < 8; ++e) xs[t][e] = _mm256_set1_epi32(v[e]);
                if constexpr (iq::grid8(K)) {
                    alignas(16) int32_t c[4];
                    _mm_store_si128((__m128i*) c, excess<K>(q));
                    for (int g = 0; g < 4; ++g) cs[t][g] = _mm256_set1_epi32(c[g]);
                }
            }
            for (int g = 0; g < ng; ++g) {
                ask(a + on + (size_t) g * iq::A_BYTES);
                if constexpr (RB > 0) ask(r + on + (size_t) g * RB);
                V u[NT];
                few<K, NT>(grid, a + (size_t) g * iq::A_BYTES, r + (size_t) g * RB, [&](auto t, auto e) __attribute__((always_inline)) { return xs[t][e]; },
                           [&](auto t, auto g_) __attribute__((always_inline)) { return cs[t][g_]; }, u);
                const __m256 D = scales_of(K, d + (size_t) g * iq::D_BYTES);
                times<NT>(IQ_EACH {
                    float* o = out[I_] + (size_t) g * 8;
                    _mm256_storeu_ps(o, _mm256_fmadd_ps(_mm256_cvtepi32_ps(u[I_]), _mm256_mul_ps(D, _mm256_broadcast_ss(x.d[I_] + b)), _mm256_loadu_ps(o)));
                });
            }
        };
        if (n == 1) { in_registers(std::integral_constant<int, 1>{}); continue; }
        if (n == 2) { in_registers(std::integral_constant<int, 2>{}); continue; }
        alignas(32) int32_t us[MB_ENT_ROWS][8];
        for (int t = 0; t < n; ++t)
            _mm256_store_si256((V*) us[t], _mm256_xor_si256(no_128(_mm256_loadu_si256((const V*) (x.q[t] + (size_t) b * 32))), _mm256_set1_epi8(-128)));
        Step st[S];
        __m256 D[S];
        for (int g0 = 0; g0 < ng; g0 += S) {
            const int k = std::min(S, ng - g0);
            for (int g = 0; g < k; ++g) {
                const uint8_t *ga = a + (size_t) (g0 + g) * iq::A_BYTES, *gr = r + (size_t) (g0 + g) * RB;
                ask(ga + on);
                if constexpr (RB > 0) ask(gr + on);
                decode<K>(grid, ga, gr, st[g]);
                D[g] = scales_of(K, d + (size_t) (g0 + g) * iq::D_BYTES);
            }
            for (int t = 0; t < n; ++t) {
                V xs[8];
                times<8>(IQ_EACH { xs[I_] = _mm256_set1_epi32(us[t][I_]); });
                const __m256 e = _mm256_broadcast_ss(x.d[t] + b);
                float* o = out[t] + (size_t) g0 * 8;
                for (int g = 0; g < k; ++g, o += 8) {
                    const V v = sums<K>(st[g], IQ_OF { return xs[E_]; });
                    _mm256_storeu_ps(o, _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_mul_ps(e, D[g]), _mm256_loadu_ps(o)));
                }
            }
        }
    }
}

constexpr uint8_t READY = 255;
// ready[b]: READY once FF block b's activations are there (null: they all are)
template <Kind K> void band8(const Grids& T, const Down& w, int nb, int ng, const Rows& x, int n, float* const* out, int pf, const std::atomic<uint8_t>* ready) {
    band8_of<K>(T, w, nb, ng, x, n, out, pf, [&](int b) __attribute__((always_inline)) {
        if (!ready) return;
        for (unsigned spin = 1; ready[b].load(std::memory_order_acquire) != READY; ++spin) {   // (as spin_until, which counts jobs)
            _mm_pause();
            if ((spin & 4095u) == 0) std::this_thread::yield();
        }
    });
}

// ---------------------------------------------------------------- by kind
struct Kernels {
    decltype(&rows8<Kind::IQ2_XXS>) rows;
    decltype(&band8<Kind::IQ2_XXS>) band;
    decltype(&prep_row<Kind::IQ2_XXS>) prep;
};
inline const Kernels& kernels(Kind k) {
    static constexpr Kernels all[] = {{rows8<Kind::IQ2_XXS>, band8<Kind::IQ2_XXS>, prep_row<Kind::IQ2_XXS>},
                                      {rows8<Kind::IQ2_XS>, band8<Kind::IQ2_XS>, prep_row<Kind::IQ2_XS>},
                                      {rows8<Kind::IQ2_S>, band8<Kind::IQ2_S>, prep_row<Kind::IQ2_S>},
                                      {rows8<Kind::IQ3_XXS>, band8<Kind::IQ3_XXS>, prep_row<Kind::IQ3_XXS>},
                                      {rows8<Kind::IQ3_S>, band8<Kind::IQ3_S>, prep_row<Kind::IQ3_S>}};
    static_assert((int) Kind::IQ2_XXS == 1 && (int) Kind::IQ2_XS == 2 && (int) Kind::IQ2_S == 3 && (int) Kind::IQ3_XXS == 4 && (int) Kind::IQ3_S == 5);
    if (k == Kind::MXFP4) throw std::logic_error("cpu pool: MXFP4 has kernels of its own");
    return all[(int) k - 1];
}

#undef IQ_FN
#undef IQ_EACH
#undef IQ_OF

}  // namespace iqk
