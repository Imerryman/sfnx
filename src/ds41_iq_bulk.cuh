// The tiles of the i-quants' units (src/iq_units.hpp) for the experts' product on the tensor cores (moe_mma.cuh). Included by
// ds41_bulk_kernels.cu. A thread takes one row-unit; a value is D x (2 s + 1) x v, exact in f32 (22 bits at most), rounded once to fp16.
// The units lie in VRAM as in RAM, so a form serves both:
//   IQ_ROWS  gate's units, then up's: row i in unit i / 32, its band i % 32 / 8
//   IQ_COLS  down's units, a unit for every 32 columns, then the D-blocks they touch; the tile's row_a holds the columns and the first FF block
constexpr int T_IQ_ROWS = 1100, T_IQ_COLS = 1200;   // + the kind
__host__ __device__ constexpr size_t iq_cols_at(int cols, int fb0) { return size_t(unsigned(fb0)) << 32 | unsigned(cols / 32); }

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
    __device__ __forceinline__ void values(float* x) const {
        using iq::Kind;
        const float D = iq::unit_scale(K, uint16_t(d));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned w = g < 2 ? a.x : a.y;
            unsigned signs;
            int scale;
            uint2 v;   // the group's eight grid values
            if constexpr (iq::grid8(K)) {
                int i;
                if constexpr (K == Kind::IQ2_XXS) i = a.x >> 8 * g & 255, signs = ksigns_iq2xs[a.y >> 7 * g & 127], scale = a.y >> 28;
                else if constexpr (K == Kind::IQ2_XS) {
                    const unsigned h = w >> 16 * (g & 1);
                    i = h & 511, signs = ksigns_iq2xs[h >> 9 & 127], scale = r >> 4 * (g / 2) & 15;
                } else i = (a.x >> 8 * g & 255) | (r >> 2 * g & 3) << 8, signs = a.y >> 8 * g & 255, scale = r >> (8 + 4 * (g / 2)) & 15;
                const uint64_t* grid = K == Kind::IQ2_XXS ? iq2xxs_grid : K == Kind::IQ2_XS ? iq2xs_grid : iq2s_grid;
                v = *reinterpret_cast<const uint2*>(grid + i);
            } else {
                const unsigned h = w >> 16 * (g & 1);
                if constexpr (K == Kind::IQ3_XXS) {
                    v = {iq3xxs_grid[h & 255], iq3xxs_grid[h >> 8 & 255]};
                    signs = ksigns_iq2xs[r >> 7 * g & 127], scale = r >> 28;
                } else {
                    v = {iq3s_grid[(h & 255) | (q >> 2 * g & 1) << 8], iq3s_grid[(h >> 8 & 255) | (q >> (2 * g + 1) & 1) << 8]};
                    signs = r >> 8 * g & 255, scale = q >> 8 & 15;
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int b = int((j < 4 ? v.x : v.y) >> 8 * (j & 3) & 255);
                x[8 * g + j] = D * float((2 * scale + 1) * (signs >> j & 1 ? -b : b));
            }
        }
    }
    __device__ __forceinline__ void put(int, int, __half* sw) const {
        if (!item) return;
        float x[32];
        if (live) values(x);
        mm_put32(x, live, threadIdx.x % MM_TPR, sw);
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
