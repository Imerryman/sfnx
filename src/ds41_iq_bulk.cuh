// The tiles of the i-quants' units (src/iq_units.hpp) for the experts' product on the tensor cores (moe_mma.cuh). Included by
// ds41_bulk_kernels.cu, after mx_half.cuh and ds41_iq_tables.hpp. A thread takes one row-unit; a value is D x (2 s + 1) x v, exact in f32 (22 bits
// at most), rounded once to fp16. |v| is one of three numbers (the 2-bit grids) or eight (the 3-bit ones), so only those are converted, once a scale,
// and byte permutes put 32 values together: a conversion a value would take a V100 longer than their bytes take to come from its memory.
// The units lie in VRAM as in RAM, so a form serves both:
//   IQ_ROWS  gate's units, then up's: row i in unit i / 32, its band i % 32 / 8
//   IQ_COLS  down's units, a unit for every 32 columns, then the D-blocks they touch; the tile's row_a holds the columns and the first FF block
constexpr int T_IQ_ROWS = 1100, T_IQ_COLS = 1200;   // + the kind
__host__ __device__ constexpr size_t iq_cols_at(int cols, int fb0) { return size_t(unsigned(fb0)) << 32 | unsigned(cols / 32); }

// ggml's grids in nibbles (ds41_iq_tables.hpp): the 2-bit ones' eight values as twice their number (8, 25, 43: 0, 2, 4), the 3-bit ones' four as their number
template <int N> struct IqGrid2 { uint32_t w[N]; };
template <int N> struct IqGrid3 { uint16_t w[N]; };
template <int N> constexpr IqGrid2<N> iq_grid2(const uint32_t (&v)[N]) {
    IqGrid2<N> t{};
    for (int i = 0; i < N; ++i) t.w[i] = v[i];
    return t;
}
constexpr IqGrid3<256> iq_grid3_xxs() {   // 4, 12, .. 52, 62: their eighths are 0 .. 7
    IqGrid3<256> t{};
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 4; ++j) t.w[i] = uint16_t(t.w[i] | (ds41::IQ_G3_XXS[i] >> (8 * j + 3) & 7) << 4 * j);
    return t;
}
constexpr IqGrid3<512> iq_grid3_s() {   // 1, 3, .. 15
    IqGrid3<512> t{};
    for (int i = 0; i < 512; ++i) t.w[i] = uint16_t(ds41::IQ_K3_S[i] & 0x7777);
    return t;
}
__device__ constexpr IqGrid2<256> IQ_GRID_2XXS = iq_grid2(ds41::IQ_E_XXS);
__device__ constexpr IqGrid2<512> IQ_GRID_2XS = iq_grid2(ds41::IQ_E_XS);
__device__ constexpr IqGrid2<1024> IQ_GRID_2S = iq_grid2(ds41::IQ_E_S);
__device__ constexpr IqGrid3<256> IQ_GRID_3XXS = iq_grid3_xxs();
__device__ constexpr IqGrid3<512> IQ_GRID_3S = iq_grid3_s();
__device__ __forceinline__ unsigned iq_bits2(__half2 h) { return *reinterpret_cast<const unsigned*>(&h); }
// a sign byte's bits, each the lowest of a nibble (ds41_iq.cuh's iq_nibbles)
__device__ __forceinline__ unsigned iq_low_bits(unsigned s) { return ((s * 0x00040201u) & 0x03007007u) * 0x49u & 0x11111111u; }

// a scale's magnitudes in fp16: up to eight low bytes, and the high bytes in the same order
struct IqMagnitudes {
    unsigned lo[2], hi[2];
    // twice each, plain and negative, for a nibble of twice the number and the sign
    __device__ __forceinline__ void of_three(float d) {
        const unsigned a = iq_bits2(__floats2half2_rn(8.f * d, 25.f * d)), b = iq_bits2(__float2half2_rn(43.f * d));
        lo[0] = __byte_perm(a, a, 0x2200), lo[1] = __byte_perm(b, b, 0x0000);
        hi[0] = __byte_perm(a, a, 0x3311) ^ 0x80008000u, hi[1] = __byte_perm(b, b, 0x1111) ^ 0x80008000u;
    }
    template <bool S> __device__ __forceinline__ void of_eight(float d) {   // IQ3_S's 1, 3, .. 15, or IQ3_XXS's 4, 12, .. 52, 62
        const unsigned a = iq_bits2(__floats2half2_rn((S ? 1.f : 4.f) * d, (S ? 3.f : 12.f) * d)), b = iq_bits2(__floats2half2_rn((S ? 5.f : 20.f) * d, (S ? 7.f : 28.f) * d));
        const unsigned c = iq_bits2(__floats2half2_rn((S ? 9.f : 36.f) * d, (S ? 11.f : 44.f) * d)), e = iq_bits2(__floats2half2_rn((S ? 13.f : 52.f) * d, (S ? 15.f : 62.f) * d));
        lo[0] = __byte_perm(a, b, 0x6420), lo[1] = __byte_perm(c, e, 0x6420);
        hi[0] = __byte_perm(a, b, 0x7531), hi[1] = __byte_perm(c, e, 0x7531);
    }
    // four values: those of sel's low four nibbles; flip: what their high bytes are xored with
    __device__ __forceinline__ void put4(unsigned sel, unsigned flip, __half2* y) const {
        const unsigned l = mx_pick(lo[0], lo[1], sel), h = mx_pick(hi[0], hi[1], sel) ^ flip;
        const unsigned a = __byte_perm(l, h, 0x5140), b = __byte_perm(l, h, 0x7362);
        y[0] = *reinterpret_cast<const __half2*>(&a), y[1] = *reinterpret_cast<const __half2*>(&b);
    }
};

template <iq::Kind K> struct IqTile {
    uint2 a;            // the row-unit's eight bytes of A, and its part of R
    unsigned r, q, d;   // (q: IQ3_S's grid bits 8 and scale)
    bool live, item;
    // A, rest, D: those of its eight rows; row: which of them
    __device__ __forceinline__ void load(const char* A, const char* rest, const char* D, int row) {
        a = reinterpret_cast<const uint2*>(A)[row];
        r = q = 0;
        if constexpr (K == iq::Kind::IQ2_XS) r = reinterpret_cast<const uint8_t*>(rest)[row];
        if constexpr (K == iq::Kind::IQ2_S) r = reinterpret_cast<const uint16_t*>(rest)[row];
        if constexpr (K == iq::Kind::IQ3_XXS || K == iq::Kind::IQ3_S) r = reinterpret_cast<const unsigned*>(rest)[row];
        if constexpr (K == iq::Kind::IQ3_S) q = reinterpret_cast<const uint16_t*>(rest + 32)[row];
        d = reinterpret_cast<const uint16_t*>(D)[row];
    }
    __device__ __forceinline__ void values(__half2* y) const {
        using iq::Kind;
        const float D = iq::unit_scale(K, uint16_t(d));
        IqMagnitudes m;
        const auto of = [&](int scale) {   // the magnitudes of the sixteen or 32 values that share this scale
            const float e = D * float(2 * scale + 1);
            if constexpr (iq::grid8(K)) m.of_three(e);
            else m.template of_eight<K == Kind::IQ3_S>(e);
        };
        if constexpr (K == Kind::IQ2_XXS) of(a.y >> 28);
        if constexpr (K == Kind::IQ3_XXS) of(r >> 28);
        if constexpr (K == Kind::IQ3_S) of(q >> 8 & 15);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned w = g < 2 ? a.x : a.y, h = w >> 16 * (g & 1);
            if constexpr (iq::grid8(K)) {
                unsigned grid, signs;
                if constexpr (K == Kind::IQ2_XXS) grid = IQ_GRID_2XXS.w[a.x >> 8 * g & 255], signs = ksigns_iq2xs[a.y >> 7 * g & 127];
                else if constexpr (K == Kind::IQ2_XS) grid = IQ_GRID_2XS.w[h & 511], signs = ksigns_iq2xs[h >> 9 & 127];
                else grid = IQ_GRID_2S.w[(a.x >> 8 * g & 255) | (r >> 2 * g & 3) << 8], signs = a.y >> 8 * g & 255;
                if constexpr (K != Kind::IQ2_XXS)
                    if (!(g & 1)) of(r >> ((K == Kind::IQ2_S ? 8 : 0) + 2 * g) & 15);
                const unsigned sel = grid | iq_low_bits(signs);
                m.put4(sel, 0, y + 4 * g), m.put4(sel >> 16, 0, y + 4 * g + 2);
            } else {
                unsigned one, two, signs;
                if constexpr (K == Kind::IQ3_XXS) one = IQ_GRID_3XXS.w[h & 255], two = IQ_GRID_3XXS.w[h >> 8 & 255], signs = ksigns_iq2xs[r >> 7 * g & 127];
                else {
                    one = IQ_GRID_3S.w[(h & 255) | (q >> 2 * g & 1) << 8], two = IQ_GRID_3S.w[(h >> 8 & 255) | (q >> (2 * g + 1) & 1) << 8];
                    signs = r >> 8 * g & 255;
                }
                const unsigned n = iq_low_bits(signs);   // a nibble 1 picks 0x80
                m.put4(one, mx_pick(0x8000u, 0u, n), y + 4 * g), m.put4(two, mx_pick(0x8000u, 0u, n >> 16), y + 4 * g + 2);
            }
        }
    }
    __device__ __forceinline__ void put(int, int, __half* sw) const {   // mm_put32's place in the tile
        if (!item) return;
        __half2 y[16];
        if (live) values(y);
        else
#pragma unroll
            for (int i = 0; i < 16; ++i) y[i] = __float2half2_rn(0.f);
        __half* to = sw + threadIdx.x / MM_TPR * MM_LD + threadIdx.x % MM_TPR * 32;
        mm_store8(to, y), mm_store8(to + 16, y + 8);
    }
};
template <iq::Kind K> struct IqRows : IqTile<K> {
    __device__ __forceinline__ void fetch(const char* we, size_t, int nrows, int row0, int k0, int kc) {
        const int u = threadIdx.x % MM_TPR, row = row0 + threadIdx.x / MM_TPR, c = k0 / 32 + u;
        this->item = u * 32 < kc;
        this->live = this->item && row < nrows;
        if (!this->live) return;
        const char* band = we + size_t(row / 32) * iq::gu_unit(K, N) + size_t(row % 32 / 8) * iq::band_bytes(K, N);
        const char* rest = band + size_t(N / 32) * iq::A_BYTES;
        this->load(band + size_t(c) * iq::A_BYTES, rest + size_t(c) * iq::rest_bytes(K), rest + size_t(N / 32) * iq::rest_bytes(K) + size_t(c / 8) * iq::D_BYTES, row % 8);
    }
};
template <iq::Kind K> struct IqCols : IqTile<K> {
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int u = threadIdx.x % MM_TPR, row = row0 + threadIdx.x / MM_TPR, b = k0 / 32 + u, nb = int(row_a & 0xffffffffu), fb0 = int(row_a >> 32);
        this->item = u * 32 < kc;
        this->live = this->item && row < nrows;
        if (!this->live) return;
        const char* unit = we + size_t(b) * iq::dn_unit(K, nrows);
        const char* rest = unit + size_t(nrows / 8) * iq::A_BYTES;
        const char* D = we + size_t(nb) * iq::dn_unit(K, nrows) + size_t((fb0 + b) / 8 - fb0 / 8) * iq::d_block(K, nrows);
        this->load(unit + size_t(row / 8) * iq::A_BYTES, rest + size_t(row / 8) * iq::rest_bytes(K), D + size_t(row / 8) * iq::D_BYTES, row % 8);
    }
};
#define FNX_IQ_TILE(kind)                                                                 \
    template <> struct MmTile<T_IQ_ROWS + int(iq::Kind::kind)> : IqRows<iq::Kind::kind> {}; \
    template <> struct MmTile<T_IQ_COLS + int(iq::Kind::kind)> : IqCols<iq::Kind::kind> {};
FNX_IQ_TILE(IQ2_XXS)
FNX_IQ_TILE(IQ2_XS)
FNX_IQ_TILE(IQ2_S)
FNX_IQ_TILE(IQ3_XXS)
FNX_IQ_TILE(IQ3_S)
#undef FNX_IQ_TILE
