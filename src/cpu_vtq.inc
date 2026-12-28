// Included inside fnx::cpu, with AVX2 and F16C.
namespace vtqk {

struct Rows {
    const int16_t* q;
    const float* d;
    int stride;        // groups between input rows
    const int* row;    // input row indices, or contiguous when null
    float* y;
    int y_stride;
    size_t block_rows = 0;    // row count per group in the group-major experiment
};

template <int Stride>
inline __m256i signs() {
    alignas(32) static constexpr auto mask = [] {
        std::array<int16_t, 16> m{};
        for (int i = 0; i < 16; ++i) m[i] = (i & Stride) ? -1 : 1;
        return m;
    }();
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(mask.data()));
}

inline __m256i hadamard16(__m256i x) {
    auto x1 = _mm256_shufflelo_epi16(x, 0xb1);
    x1 = _mm256_shufflehi_epi16(x1, 0xb1);
    x = _mm256_add_epi16(x1, _mm256_sign_epi16(x, signs<1>()));
    auto x2 = _mm256_shufflelo_epi16(x, 0x4e);
    x2 = _mm256_shufflehi_epi16(x2, 0x4e);
    x = _mm256_add_epi16(x2, _mm256_sign_epi16(x, signs<2>()));
    x = _mm256_add_epi16(_mm256_shuffle_epi32(x, 0x4e), _mm256_sign_epi16(x, signs<4>()));
    return _mm256_add_epi16(_mm256_permute2x128_si256(x, x, 1), _mm256_sign_epi16(x, signs<8>()));
}

inline void butterfly(__m256i& a, __m256i& b) {
    const auto sum = _mm256_add_epi16(a, b);
    b = _mm256_sub_epi16(a, b);
    a = sum;
}

inline __m256i diagonal(int v) {
    alignas(32) static constexpr auto mask = [] {
        std::array<int16_t, 64> m{};
        for (int i = 0; i < 64; ++i) m[i] = (vtq::sign_word(i / 32) >> (i % 32) & 1) ? -1 : 1;
        return m;
    }();
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(mask.data() + 16 * (v % 4)));
}

struct Q32 {
    __m256i lo, hi;
};

inline Q32 widen(const int8_t* q) {
    return {_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q))),
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16)))};
}

// H64 has four H32 quadrants, with the lower-right quadrant negated. Each 32-value
// scale can stay outside its dot by moving H32 and the sign diagonal to that group's q8.
inline Q32 forward(Q32 x, int group) {
    x.lo = hadamard16(_mm256_sign_epi16(x.lo, diagonal(2 * group)));
    x.hi = hadamard16(_mm256_sign_epi16(x.hi, diagonal(2 * group + 1)));
    butterfly(x.lo, x.hi);
    return x;
}

inline void rotate_group(const int8_t* q, int group, int16_t* out) {
    const Q32 x = forward(widen(q), group);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), x.lo);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 16), x.hi);
}

inline void prep(const uint8_t* x, int groups, float* d, int16_t* q, size_t group_stride) {
    for (int u = 0; u < groups; ++u) {
        d[u] = _cvtsh_ss(vtq::read16(x + 36 * u));
        rotate_group(reinterpret_cast<const int8_t*>(x + 36 * u + 4), u % vtq::FF_PER_BLOCK, q + group_stride * u);
    }
}

struct DecodeTables {
    int broad[8 * 4096], narrow[8 * 256];

    DecodeTables() {
        for (int bank = 0; bank < 8; ++bank) {
            for (unsigned index = 0; index < 4096; ++index) {
                uint32_t packed = 0;
                for (int j = 0; j < 4; ++j) {
                    const int code = ((index >> (2 * j)) & 3) | (((index >> (8 + j)) & 1) << 2);
                    packed |= uint32_t(uint8_t(vtq::code(bank, code, true))) << (8 * j);
                }
                broad[bank * 4096 + index] = int(packed);
            }
            for (unsigned index = 0; index < 256; ++index) {
                uint32_t packed = 0;
                unsigned parity = index & 1;
                for (int j = 0; j < 3; ++j) {
                    const unsigned code = (index >> (1 + 2 * j)) & 3;
                    parity ^= code;
                    packed |= uint32_t(uint8_t(vtq::code(bank, code, false))) << (8 * j);
                }
                const int last = ((index >> 6) & 2) | (parity & 1);
                narrow[bank * 256 + index] = int(packed | (uint32_t(uint8_t(vtq::code(bank, last, false))) << 24));
            }
        }
    }
};

inline const DecodeTables& tables() {
    static const DecodeTables value;
    return value;
}

// Both halves use the same 8 banks and 64 two-value indices. Gather dwords
// so every row still occupies one lane before the two halves are joined.
struct PairTable {
    int value[8 * 64];

    PairTable() {
        for (int bank = 0; bank < 8; ++bank)
            for (int i = 0; i < 64; ++i) {
                const int lo = (i & 3) | ((i >> 2) & 4);
                const int hi = ((i >> 2) & 3) | ((i >> 3) & 4);
                value[64 * bank + i] = uint8_t(vtq::code(bank, lo, true)) | (unsigned(uint8_t(vtq::code(bank, hi, true))) << 8);
            }
    }
};

inline const PairTable& pair_table() {
    static const PairTable value;
    return value;
}

struct Codeword {
    __m256i broad, narrow;
};
struct Lattice {
    Codeword stream[4][4];
};

template <int Select>
inline __m256i word_pairs(__m256i lo, __m256i hi) {
    return _mm256_unpacklo_epi64(_mm256_shuffle_epi32(lo, Select), _mm256_shuffle_epi32(hi, Select));
}

template <bool Pairs = false>
inline void decode_tile(const uint8_t* tile, const DecodeTables& tab, Lattice& codes) {
    const int* pair = Pairs ? pair_table().value : nullptr;
    for (int q = 0; q < 4; ++q) {
        const auto* base = tile + vtq::base_offset(q, 0);
        const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base));
        const auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 32));
        // One codeword per dword in rows 0,1,4,5 / 2,3,6,7. Keeping this order
        // lets the dot's final horizontal add put the outputs back in row order.
        const __m256i pairs[] = {word_pairs<0x88>(lo, hi), word_pairs<0xdd>(lo, hi)};
        auto high = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + vtq::high_offset(q, 0))));
        high = _mm256_permute4x64_epi64(high, _MM_SHUFFLE(3, 1, 2, 0));
        auto state = _mm256_setzero_si256();
        for (int step = 0; step < 4; ++step) {
            const auto word = step % 2 ? _mm256_srli_epi32(pairs[step / 2], 16) : pairs[step / 2];
            const auto bank = _mm256_or_si256(state, _mm256_and_si256(word, _mm256_set1_epi32(1)));
            state = _mm256_or_si256(_mm256_and_si256(word, _mm256_set1_epi32(2)),
                                   _mm256_and_si256(_mm256_srli_epi32(word, 1), _mm256_set1_epi32(4)));
            const auto low = _mm256_and_si256(_mm256_srli_epi32(word, 1), _mm256_set1_epi32(255));
            __m256i broad;
            if constexpr (Pairs) {
                const auto a = _mm256_or_si256(_mm256_and_si256(low, _mm256_set1_epi32(15)),
                                               _mm256_and_si256(_mm256_slli_epi32(high, 4), _mm256_set1_epi32(48)));
                const auto b = _mm256_or_si256(_mm256_srli_epi32(low, 4),
                                               _mm256_and_si256(_mm256_slli_epi32(high, 2), _mm256_set1_epi32(48)));
                const auto base = _mm256_slli_epi32(bank, 6);
                const auto first = _mm256_i32gather_epi32(pair, _mm256_or_si256(base, a), 4);
                const auto last = _mm256_i32gather_epi32(pair, _mm256_or_si256(base, b), 4);
                broad = _mm256_or_si256(first, _mm256_slli_epi32(last, 16));
            } else {
                const auto top = _mm256_slli_epi32(_mm256_and_si256(high, _mm256_set1_epi32(15)), 8);
                const auto index = _mm256_or_si256(_mm256_slli_epi32(bank, 12), _mm256_or_si256(top, low));
                broad = _mm256_i32gather_epi32(tab.broad, index, 4);
            }
            high = _mm256_srli_epi32(high, 4);
            auto parity = _mm256_xor_si256(word, _mm256_srli_epi32(word, 4));
            parity = _mm256_xor_si256(parity, _mm256_srli_epi32(parity, 2));
            parity = _mm256_and_si256(_mm256_srli_epi32(parity, 1), _mm256_set1_epi32(1));
            const auto rest = _mm256_and_si256(_mm256_srli_epi32(word, 8), _mm256_set1_epi32(254));
            const auto narrow = _mm256_or_si256(_mm256_slli_epi32(bank, 8), _mm256_or_si256(rest, parity));
            codes.stream[q][step] = {broad, _mm256_i32gather_epi32(tab.narrow, narrow, 4)};
        }
    }
}

template <bool Minus>
inline Q32 pair_weights(__m256i a, __m256i b) {
    const auto alo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a));
    const auto ahi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1));
    const auto blo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b));
    const auto bhi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1));
    if constexpr (Minus) return {_mm256_sub_epi16(alo, blo), _mm256_sub_epi16(ahi, bhi)};
    else return {_mm256_add_epi16(alo, blo), _mm256_add_epi16(ahi, bhi)};
}

struct WeightGroup {
    Q32 chunk[8];  // each chunk holds four coefficients of each weight row
};

template <bool Minus>
inline void prepare_group(const Lattice& codes, int step, WeightGroup& w) {
    for (int q = 0; q < 2; ++q)
        for (int j = 0; j < 2; ++j) {
            const auto& a = codes.stream[q][step + j];
            const auto& b = codes.stream[q + 2][step + j];
            w.chunk[4 * q + 2 * j] = pair_weights<Minus>(a.broad, b.broad);
            w.chunk[4 * q + 2 * j + 1] = pair_weights<Minus>(a.narrow, b.narrow);
        }
}

inline void prepare_group(const Lattice& codes, int group, WeightGroup& w) {
    const int step = group & 2;
    if (group & 1) prepare_group<true>(codes, step, w);
    else prepare_group<false>(codes, step, w);
}

inline __m256i dot_group(const WeightGroup& w, const int16_t* q) {
    // Each pair is at most 2 * 256 * 4096 = 2^21 in magnitude.
    // The full 32-value sum still fits in int32.
    auto lo = _mm256_setzero_si256(), hi = lo;
    for (int j = 0; j < 8; ++j) {
        const auto x = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 4 * j)));
        lo = _mm256_add_epi32(lo, _mm256_madd_epi16(w.chunk[j].lo, x));
        hi = _mm256_add_epi32(hi, _mm256_madd_epi16(w.chunk[j].hi, x));
    }
    return _mm256_hadd_epi32(lo, hi);
}

// Each tile is decoded once, even when a window's expert appears in several batches.
template <bool Pairs = false, bool Blocks = false, bool Prefetch = false>
inline void project(const uint8_t* tile, size_t tile_stride, int first, int groups,
                    const Rows& x, int n) {
    const DecodeTables& tab = tables();
    for (int u = 0; u < groups;) {
        const int count = std::min(groups - u, vtq::FF_PER_BLOCK - first);
        if constexpr (Prefetch) {
            if (u + count < groups)
                for (size_t byte = 0; byte < vtq::TILE_BYTES; byte += 64)
                    _mm_prefetch(reinterpret_cast<const char*>(tile + tile_stride + byte), _MM_HINT_T0);
        }
        Lattice codes;
        decode_tile<Pairs>(tile, tab, codes);
        WeightGroup w[vtq::FF_PER_BLOCK];
        for (int j = 0; j < count; ++j) prepare_group(codes, first + j, w[j]);
        const __m256 d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile))),
                                       _mm256_set1_ps(0.0625f));
        for (int t = 0; t < n; ++t) {
            const size_t row = x.row ? x.row[t] : t;
            const size_t at = row * x.stride + u;
            const size_t q_at = Blocks ? u * x.block_rows + row : at;
            const size_t q_stride = Blocks ? x.block_rows : 1;
            float* y = x.y + size_t(t) * x.y_stride;
            __m256 acc = u ? _mm256_loadu_ps(y) : _mm256_setzero_ps();
            for (int j = 0; j < count; ++j) {
                const __m256 e = _mm256_mul_ps(d, _mm256_set1_ps(x.d[at + j]));
                const auto sum = _mm256_cvtepi32_ps(dot_group(w[j], x.q + 32 * (q_at + j * q_stride)));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(sum, e));
            }
            _mm256_storeu_ps(y, acc);
        }
        u += count;
        first = 0;
        if (u < groups) tile += tile_stride;
    }
}

template <bool Prefetch>
inline void project_layout(const uint8_t* tile, size_t tile_stride, int first, int groups,
                           const Rows& x, int n, const VtqPoolOpts& opts) {
    if (opts.pairs) {
        if (opts.blocks) return project<true, true, Prefetch>(tile, tile_stride, first, groups, x, n);
        return project<true, false, Prefetch>(tile, tile_stride, first, groups, x, n);
    }
    if (opts.blocks) return project<false, true, Prefetch>(tile, tile_stride, first, groups, x, n);
    project<false, false, Prefetch>(tile, tile_stride, first, groups, x, n);
}

inline void project_with(const uint8_t* tile, size_t tile_stride, int first, int groups,
                         const Rows& x, int n, const VtqPoolOpts& opts) {
    if (opts.prefetch) return project_layout<true>(tile, tile_stride, first, groups, x, n, opts);
    project_layout<false>(tile, tile_stride, first, groups, x, n, opts);
}

}  // namespace vtqk
