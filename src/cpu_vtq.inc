// Included inside fnx::cpu, with AVX2 and F16C.
namespace vtqk {

inline constexpr int MAX_ROWS = 8;
struct Rows {
    const int8_t* q[MB_ENT_ROWS];
    const float* d[MB_ENT_ROWS];
    size_t stride;  // bytes between adjacent q8 groups (36 for input, 32 for h)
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
        constexpr uint32_t bits[] = {0xD4B26E19u, 0x71E8A34Du};
        for (int i = 0; i < 64; ++i) m[i] = (bits[i / 32] >> (i % 32) & 1) ? -1 : 1;
        return m;
    }();
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(mask.data() + 16 * (v % 4)));
}

inline void inverse(const int16_t* lattice, __m256i (&w)[8]) {
    for (int v = 0; v < 8; ++v)
        w[v] = hadamard16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lattice + 16 * v)));
    for (int v = 0; v < 8; v += 2) butterfly(w[v], w[v + 1]);
    for (int v : {0, 1, 4, 5}) butterfly(w[v], w[v + 2]);
    for (int v = 0; v < 8; ++v) w[v] = _mm256_sign_epi16(w[v], diagonal(v));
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

inline Q32 combine(const int16_t* lattice, int group) {
    const int16_t* p = lattice + group / 2 * 64;
    auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
    auto lo2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
    auto hi2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 48));
    return group % 2 ? Q32{_mm256_sub_epi16(lo, lo2), _mm256_sub_epi16(hi, hi2)}
                     : Q32{_mm256_add_epi16(lo, lo2), _mm256_add_epi16(hi, hi2)};
}

inline int dot(Q32 w, Q32 x) {
    // Worst adjacent pair is 2 * (64 * 128) * 128 = 2^21. With H32 on x it is
    // 2 * (2 * 128) * (32 * 128), also 2^21. Even summing 16 pairs fits int32.
    const auto p = _mm256_add_epi32(_mm256_madd_epi16(w.lo, x.lo), _mm256_madd_epi16(w.hi, x.hi));
    auto s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

inline void prep(const uint8_t* x, int groups, float* d) {
    for (int u = 0; u < groups; ++u) d[u] = _cvtsh_ss(vtq::read16(x + 36 * u));
}

// Project eight weight rows. The first tile can start partway through its block;
// x is already local to the logical interval, even when a neighbor holds the same tile.
inline void project(const uint8_t* tile, size_t tile_stride, int first, int groups,
                    const Rows& x, int t0, int n, float* const* y) {
    float acc[MAX_ROWS][vtq::ROWS] = {};
    for (int u = 0; u < groups;) {
        const int count = std::min(groups - u, vtq::FF_PER_BLOCK - first);
        Q32 q[MAX_ROWS][vtq::FF_PER_BLOCK];
        for (int t = 0; t < n; ++t)
            for (int j = 0; j < count; ++j)
                q[t][j] = widen(x.q[t0 + t] + (u + j) * x.stride);
        for (int r = 0; r < vtq::ROWS; ++r) {
            alignas(32) int16_t lattice[vtq::BLOCK];
            __m256i w[8];
            vtq::decode_rotated(tile, r, lattice);
            inverse(lattice, w);
            const float d = _cvtsh_ss(vtq::scale_bits(tile, r)) * 0.0625f;
            for (int t = 0; t < n; ++t) {
                float a = acc[t][r];
                for (int j = 0; j < count; ++j) {
                    const int v = 2 * (first + j);
                    a += float(dot({w[v], w[v + 1]}, q[t][j])) * (d * x.d[t0 + t][u + j]);
                }
                acc[t][r] = a;
            }
        }
        u += count;
        first = 0;
        if (u < groups) tile += tile_stride;
    }
    for (int t = 0; t < n; ++t) std::memcpy(y[t], acc[t], sizeof(acc[t]));
}

}  // namespace vtqk
