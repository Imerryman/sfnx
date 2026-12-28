// A warp reads the four T2.5 streams of eight weight rows (src/vtq_units.hpp).
// Included inside the VTQ kernels' anonymous namespace.
constexpr unsigned VTQ_WARP = 0xffffffffu;
constexpr int VTQ_THREADS = 256, VTQ_KU = N / 32;

struct VtqBook {
    unsigned wide0, wide1, narrow;
};
struct VtqBooks {
    VtqBook bank[8];
};
constexpr unsigned vtq_book_word(int bank, int first, bool wide) {
    unsigned w = 0;
    for (int i = 0; i < 4; ++i)
        w |= (unsigned(vtq::code(bank, first + i, wide)) & 255u) << (8 * i);
    return w;
}
constexpr VtqBooks vtq_books() {
    VtqBooks books{};
    for (int bank = 0; bank < 8; ++bank)
        books.bank[bank] = {vtq_book_word(bank, 0, true), vtq_book_word(bank, 4, true), vtq_book_word(bank, 0, false)};
    return books;
}
__device__ constexpr VtqBooks VTQ_BOOKS = vtq_books();

struct VtqStream {
    uint2 base;
    unsigned high;
    uint16_t scale;
};
__device__ __forceinline__ VtqStream vtq_load(const uint8_t* tile, int stream, int row) {
    return {__ldg(reinterpret_cast<const uint2*>(tile + vtq::base_offset(stream, row))),
            __ldg(reinterpret_cast<const uint16_t*>(tile + vtq::high_offset(stream, row))),
            __ldg(reinterpret_cast<const uint16_t*>(tile + 2 * row))};
}
__device__ __forceinline__ uint2 vtq_step(unsigned word, unsigned high, int& state, const VtqBook* books) {
    const VtqBook book = books[2 * state + (word & 1)];
    state = (word >> 1 & 1u) | (word >> 2 & 2u);
    const unsigned wide = (word >> 1 & 3u) | (word << 1 & 0x30u) | (word << 3 & 0x300u) | (word << 5 & 0x3000u);
    const unsigned high_bits = (high << 2 & 4u) | (high << 5 & 0x40u) | (high << 8 & 0x400u) | (high << 11 & 0x4000u);
    const unsigned last = (word >> 14 & 2u) | (__popc(word & 0x2aaau) & 1u);
    const unsigned narrow = (word >> 9 & 3u) | (word >> 7 & 0x30u) | (word >> 5 & 0x300u) | (last << 12);
    return make_uint2(__byte_perm(book.wide0, book.wide1, wide | high_bits), __byte_perm(book.narrow, book.narrow, narrow));
}
template <int STEP>
__device__ __forceinline__ uint2 vtq_step(const VtqStream& src, int& state, const VtqBook* books) {
    const unsigned word = (STEP < 2 ? src.base.x : src.base.y) >> (16 * (STEP % 2));
    return vtq_step(word, src.high >> (4 * STEP), state, books);
}

// One activation unit, independently of its partner's q8 scale. H32's signed
// int16 results split into two signed bytes, v = low + 256 * high.
struct VtqAct {
    uint2 q[8];
    float scale;
};
struct VtqWeights {
    uint2 q[4];
    float scale;
};
__device__ __forceinline__ VtqWeights vtq_unpack(const VtqStream& src, const VtqBook* books) {
    int state = 0;
    const uint2 a = vtq_step<0>(src, state, books);
    const uint2 b = vtq_step<1>(src, state, books);
    const uint2 c = vtq_step<2>(src, state, books);
    const uint2 d = vtq_step<3>(src, state, books);
    return {{a, b, c, d}, vtq::unit_scale(src.scale)};
}

// Expand four adjacent two-bit selectors to one per nibble. The next
// trellis state is carried in the base word, so each step can take its
// incoming state directly from the preceding word.
__device__ __forceinline__ unsigned vtq_spread_selectors(unsigned v) {
    v = (v | v << 4) & 0x0f0fu;
    return (v | v << 2) & 0x3333u;
}

template <int STEP>
__device__ __forceinline__ uint2 vtq_fast_step(const VtqStream& s, const VtqBook* books) {
    const unsigned base = STEP < 2 ? s.base.x : s.base.y;
    const unsigned word = base >> (16 * (STEP % 2));
    const unsigned prev = STEP == 0 ? 0 : STEP == 2 ? s.base.x >> 16 : base;
    const unsigned bank = (word & 1u) | (prev & 2u) | (prev >> 1 & 4u);
    const VtqBook book = books[bank];
    unsigned hi = s.high >> (4 * STEP) & 15u;
    hi = (hi | hi << 6) & 0x0303u;
    hi = (hi | hi << 3) & 0x1111u;
    const unsigned wide = vtq_spread_selectors(word >> 1 & 255u) | hi << 2;
    const unsigned last = (word >> 14 & 2u) | (__popc(word & 0x2aaau) & 1u);
    const unsigned narrow = vtq_spread_selectors((word >> 9 & 63u) | last << 6);
    return make_uint2(__byte_perm(book.wide0, book.wide1, wide), __byte_perm(book.narrow, book.narrow, narrow));
}

__device__ __forceinline__ VtqWeights vtq_unpack_fast(const VtqStream& s, const VtqBook* books) {
    return {{vtq_fast_step<0>(s, books), vtq_fast_step<1>(s, books),
             vtq_fast_step<2>(s, books), vtq_fast_step<3>(s, books)}, vtq::unit_scale(s.scale)};
}

template <int HALF>
__device__ __forceinline__ float vtq_term(const VtqWeights& w, const VtqAct& a, int stream, bool upper, float acc) {
    const int at = (stream & 1) * 4;
    int lo = 0, hi = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint2 word = w.q[HALF * 2 + k / 2], x = a.q[at + k];
        const int ww = int(k % 2 ? word.y : word.x);
        lo = __dp4a(ww, int(x.x), lo);
        hi = __dp4a(ww, int(x.y), hi);
    }
    int sum = lo + 256 * hi;
    if (upper && stream >= 2) sum = -sum;
    sum += __shfl_xor_sync(VTQ_WARP, sum, 8);
    sum += __shfl_xor_sync(VTQ_WARP, sum, 16);
    return fmaf(float(sum), w.scale * a.scale, acc);
}

struct VtqArgs {
    MxExperts w;
    int fb0, ffs;
    const Job* jobs;
    const int* njobs;
    const int8_t* x;
    const float* xd;
    const float* pw;
    float lim;
    float* gu;
    int8_t* h;
    float* hd;
    float* out;
    int os;
};

__device__ __forceinline__ const uint8_t* vtq_expert(const MxExperts& w, int e) {
    return reinterpret_cast<const uint8_t*>(w.ep ? w.ep[e] : static_cast<const char*>(w.p) + size_t(e) * w.stride);
}

template <bool DOWN>
__device__ __forceinline__ const uint8_t* vtq_tile(const uint8_t* weights, int band, int block) {
    return weights + (DOWN ? vtq::dn_tile(block, band, N) : vtq::gu_tile(band, block, N));
}

// Bulk uses the engine's fp16 activations and a once-rounded fp16 weight
// tile. Keep the whole 128-column tile so a cut never restarts a trellis.
template <int HALF>
__device__ __forceinline__ void vtq_put_half(const VtqWeights& w, __half* dst, int stream, int col0, int cols) {
    int v[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const uint2 p = w.q[HALF * 2 + k / 8];
        v[k] = int(int8_t((k % 8 < 4 ? p.x : p.y) >> (8 * (k % 4))));
    }
#pragma unroll
    for (int s = 1; s < 16; s *= 2)
#pragma unroll
        for (int k = 0; k < 16; ++k)
            if ((k & s) == 0) {
                const int a = v[k], b = v[k + s];
                v[k] = a + b;
                v[k + s] = a - b;
            }
#pragma unroll
    for (int s = 1; s < 4; s *= 2)
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int other = __shfl_xor_sync(VTQ_WARP, v[k], s * 8);
            v[k] = other + ((stream & s) ? -v[k] : v[k]);
        }
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int i = stream * 16 + k;
        const unsigned col = unsigned(col0 + HALF * 64 + i);
        dst[HALF * 64 + i] = col < unsigned(cols)
            ? __float2half_rn(float(vtq::negative(i) ? -v[k] : v[k]) * w.scale)
            : __float2half_rn(0.f);
    }
}
